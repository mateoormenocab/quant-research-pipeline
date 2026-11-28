"""Ensemble stage: OR / AND ensembles, Boruta-style shadow tests, quality gates and sensitivity.

The engine, run loop, quality filter and final sensitivity are copied verbatim from the
original research notebook 02_boruta_ensemble.ipynb (methodology v1.4). Only the
plumbing for persistence, incremental runs and dashboards is left out.
"""
import itertools
import time

import numpy as np
import pandas as pd
import vectorbt as vbt

from .backtest import load_data, make_windows, sensitivity_variants, shift_for_execution
from .settings import FEES, FREQ, INIT_CASH, SLIPPAGE, STRATEGIES, WARMUP_BARS
from .strategies import (IndicatorCache, PARAM_NAMES, get_signals, param_label,
                         params_from_dict, params_to_dict)

# ---------------------------------------------------------------- settings --
# Values from the original notebook's configuration cell. Not tuned against OOS.
V1_ACTIVE_STRATEGIES = [
    "TEMA", "EMA_DUAL", "SMA_DUAL", "MACD", "STC_REGIME", "SCHAFF_STC", "BB_BOUNCE",
    "BB_SQUEEZE_OG", "BB_SQUEEZE", "GOLDEN_CROSS", "SMA200_REGIME", "DONCHIAN",
    "SUPERTREND", "DOUBLE_KAMA",
]
STRATEGY_CATEGORY = {s: "TREND_FOLLOWING" for s in V1_ACTIVE_STRATEGIES}
STRATEGY_CATEGORY["BB_BOUNCE"] = "MEAN_REVERSION"
BORUTA_UNIVERSE = "ALL"
BORUTA_EXCLUDE_STRATEGIES = ["GOLDEN_CROSS", "BB_BOUNCE"]
BORUTA_ELIGIBLE_STRATEGIES = [s for s in V1_ACTIVE_STRATEGIES if s not in BORUTA_EXCLUDE_STRATEGIES]

WFV_OOS_YEARS = 1          # yearly diagnostic folds inside the OOS window
BORUTA_SHUFFLES = 50
TOP_N_BORUTA = 25          # per ticker and per logic, ranked by IS_Sharpe
RANDOM_SEED = 42

ENSEMBLE_LOGICS = ["OR_EVENT", "AND_STATE"]
OR_MAX_SIZE = 3
AND_SIZE = 2
LOGIC_SIZES = {"OR_EVENT": tuple(range(1, OR_MAX_SIZE + 1)), "AND_STATE": (AND_SIZE,)}

FILTER_IS_SHARPE_MIN = 1.0
FILTER_OOS_SHARPE_MIN = 0.8
FILTER_WINRATE_MIN = 0.0
FILTER_PF_MIN = 0.0
FILTER_SHARPE_DELTA_MAX = 0.40
MIN_OOS_TRADES = 7

SENS_STEPS = 3
SENS_HIGH = 35.0
SENS_MED = 15.0

CANDIDATES = {}


def load_candidates(handoff):
    """One candidate per (ticker, strategy) from the IS-only hand-off of Project 1,
    restricted to the eligible strategies, in the original's member order."""
    assert all(x["selected_by"] == "IS_SHARPE_ONLY" for x in handoff), "hand-off not IS-only"
    CANDIDATES.clear()
    for b in handoff:
        if b["strategy"] not in BORUTA_ELIGIBLE_STRATEGIES:
            continue
        p = params_from_dict(b["strategy"], b["best_params"])
        CANDIDATES.setdefault(b["ticker"], []).append({
            "strategy": b["strategy"], "params": p, "params_dict": b["best_params"],
            "label": param_label(b["strategy"], p), "is_metrics": b["is_metrics"]})
    for t in CANDIDATES:
        CANDIDATES[t].sort(key=lambda c: BORUTA_ELIGIBLE_STRATEGIES.index(c["strategy"]))
    return CANDIDATES


def universe_combos(member_names, logic):
    """Every index tuple this logic admits over `member_names`.

    Order-insensitive, no repeats, no strategy twice in one ensemble. Sizes come
    from LOGIC_SIZES, so a pool smaller than a given size simply yields nothing
    at that size rather than raising."""
    sizes = LOGIC_SIZES.get(logic)
    if sizes is None:
        raise ValueError(f"unknown logic: {logic}")
    n = len(member_names)
    return [c for r in sizes if r <= n for c in itertools.combinations(range(n), r)]


def n_ensembles_for(member_names, logic):
    """How many ensembles these members produce under one logic."""
    return len(universe_combos(member_names, logic))


def logic_applicable(n_candidates, logic):
    """Whether a logic can form ANY ensemble from a pool of this size.

    Purely combinatorial: a logic needs at least min(LOGIC_SIZES[logic])
    candidates. Derived from the pool size and the declared sizes -- never from
    a hardcoded strategy name. When two or more MEAN_REVERSION strategies exist,
    AND_STATE becomes applicable to that universe with no code change.

    NOT applicable is not a failure; it means no such ensemble exists."""
    sizes = LOGIC_SIZES.get(logic)
    if sizes is None:
        raise ValueError(f"unknown logic: {logic}")
    return n_candidates >= min(sizes)


def sharpe(returns, ann):
    """The original notebook's ensemble Sharpe (cell 14): mean/std * sqrt(ann),
    -1.0 when the series has no dispersion."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return -1.0
    std = r.std()
    return float(r.mean() / std * np.sqrt(ann)) if std > 0 else -1.0


def oos_year_folds(n_val_bars, ann):
    """Non-overlapping yearly blocks INSIDE the val window. Diagnostic only --
    OOS_Sharpe is computed over the whole val window, not from these."""
    step = int(ann * WFV_OOS_YEARS)
    folds, cursor = [], 0
    while cursor + step <= n_val_bars:
        folds.append((cursor, cursor + step))
        cursor += step
    return folds


def ensemble_portfolio(entries, exits, eval_close):
    return vbt.Portfolio.from_signals(
        eval_close, entries, exits,
        init_cash=INIT_CASH, fees=FEES, slippage=SLIPPAGE, freq=FREQ)


def prepare_ticker(ticker):
    """Cached prices, notebook 01's windows, and each member's raw signals on
    all three evaluation windows."""
    df, source = load_data(ticker)
    w = make_windows(df)                       # <- notebook 01, source of truth
    ann = w["trading_days_per_year"]

    windows = {
        # name : (indicator window, P&L window)
        "is":   (w["train"],    w["train_eval"]),
        "oos":  (w["val_seed"], w["val"]),
    }
    caches = {k: IndicatorCache(v[0]) for k, v in windows.items()}

    members = []
    for c in CANDIDATES[ticker]:
        raw = {k: get_signals(c["strategy"], c["params"], windows[k][0], cache=caches[k])
               for k in windows}
        members.append({**c, "raw": raw})

    folds = oos_year_folds(len(w["val"]), ann)
    return {"ticker": ticker, "df": df, "source": source, "w": w, "ann": ann,
            "market": w["market_label"], "windows": windows, "caches": caches,
            "members": members, "folds": folds}


def combine_or_raw(raws):
    """entry_A OR entry_B OR entry_C, on the RAW (unshifted) signals."""
    entries, exits = raws[0]
    entries, exits = entries.copy(), exits.copy()
    for e, x in raws[1:]:
        entries = entries | e
        exits = exits | x
    return entries, exits


def member_raw_state(entries, exits):
    """RAW long/flat state of ONE member, reconstructed from its raw events.

        raw entry -> bullish
        raw exit  -> flat
        neither   -> hold the previous state

    Initial state is FLAT.

    SAME-BAR CONFLICT: if a member has raw entry AND raw exit on the same bar,
    the PREVIOUS state is HELD. Entry does not win, exit does not win. This
    matches the project's conflict-neutral convention (vectorbt ignores a bar
    carrying both), and it refuses to invent a transition where two opposite
    events occur simultaneously and the true intent is undefined.

    Causal: bar i reads only bar i's events and the state at bar i-1.
    """
    ev = np.asarray(entries, dtype=bool)
    xv = np.asarray(exits, dtype=bool)
    state = np.zeros(len(ev), dtype=bool)
    cur = False
    for i in range(len(ev)):
        e, x = ev[i], xv[i]
        if e and not x:
            cur = True
        elif x and not e:
            cur = False
        # e and x together, or neither: hold `cur` unchanged
        state[i] = cur
    return pd.Series(state, index=entries.index, dtype=bool)


def state_to_raw_events(state):
    """Transitions of a combined state back into RAW ensemble events.

        entry <- state goes False -> True
        exit  <- state goes True  -> False

    The state before bar 0 is FLAT, so a series starting True opens on bar 0.
    Entry and exit can never be True on the same bar by construction.
    """
    prev = state.shift(1, fill_value=False)
    return (state & ~prev), (~state & prev)


def combine_and_raw(raws):
    """AND on member STATES, not on member events.

    `entry_A & entry_B` would be wrong: entries are events, and two members
    almost never fire on the same bar, so that form would miss essentially every
    real agreement. Instead each member's raw state is reconstructed, the states
    are intersected, and transitions of the intersection become the ensemble's
    raw events.
    """
    combined = None
    for e, x in raws:
        st = member_raw_state(e, x)
        combined = st if combined is None else (combined & st)
    return state_to_raw_events(combined)


def combine_raw(raws, logic):
    """The ONLY logic-specific step in the engine."""
    if logic == "OR_EVENT":
        return combine_or_raw(raws)
    if logic == "AND_STATE":
        return combine_and_raw(raws)
    raise ValueError(f"unknown ensemble logic: {logic}")


def ensemble_raw_signals(ctx, member_idx, window, logic):
    """Combined RAW (unshifted) ensemble events on `window`."""
    raws = [ctx["members"][i]["raw"][window] for i in member_idx]
    return combine_raw(raws, logic)


def ensemble_signals(ctx, member_idx, window, logic):
    """Combine the members on `window`, apply the single shift(1), drop warmup."""
    e_raw, x_raw = ensemble_raw_signals(ctx, member_idx, window, logic)
    idx = ctx["windows"][window][0].index
    entries = shift_for_execution(e_raw, idx).iloc[WARMUP_BARS:]
    exits = shift_for_execution(x_raw, idx).iloc[WARMUP_BARS:]
    return entries, exits


def _portfolio_for(ctx, member_idx, window, logic):
    entries, exits = ensemble_signals(ctx, member_idx, window, logic)
    return ensemble_portfolio(entries, exits, ctx["windows"][window][1]["Close"])


def evaluate_ensemble(ctx, member_idx, logic):
    """One ensemble, under one logic.

    IS gives the ranking metric and nothing else. EVERY validation metric comes
    from a single OOS portfolio built on the untouched val window:

        val_seed -> indicators/signals -> one shift(1) -> drop the 220 seed bars
                 -> Portfolio.from_signals on val only

    No full-sample portfolio is built; V1 does not use full-sample metrics.
    """
    ann = ctx["ann"]

    pf_is = _portfolio_for(ctx, member_idx, "is", logic)
    is_sh = sharpe(pf_is.returns(), ann)

    pf_oos = _portfolio_for(ctx, member_idx, "oos", logic)
    oos_rets = pf_oos.returns()
    try:
        oos_wr = float(pf_oos.trades.win_rate())
        oos_pf = float(pf_oos.trades.profit_factor())
    except Exception:
        oos_wr = oos_pf = np.nan

    # yearly blocks inside val -- reported, never used to build OOS_Sharpe
    fold_sharpes = [round(sharpe(oos_rets.iloc[s:e], ann), 4) for s, e in ctx["folds"]]

    return {
        "IS_Sharpe": round(is_sh, 4),
        "IS_Trades": int(len(pf_is.trades)),
        "OOS_Sharpe": round(sharpe(oos_rets, ann), 4),   # complete val window
        "OOS_Total_Return": float(pf_oos.total_return()),
        "OOS_MaxDD": float(pf_oos.max_drawdown()),
        "OOS_WinRate": oos_wr,
        "OOS_ProfitFactor": oos_pf,
        "OOS_Trades": int(len(pf_oos.trades)),
        "OOS_Fold_Sharpes": fold_sharpes,
        "_oos_sharpe_raw": sharpe(oos_rets, ann),
    }


# ------------------------------------------------------------- Boruta -------

def position_schedule(entries, exits):
    """Long/flat state implied by execution-ready signals: entry -> 1,
    exit -> 0, otherwise hold."""
    ev, xv = entries.to_numpy(), exits.to_numpy()
    pos = np.zeros(len(ev), dtype=np.int8)
    state = 0
    for i in range(len(ev)):
        if ev[i]:
            state = 1
        elif xv[i]:
            state = 0
        pos[i] = state
    return pos


def schedule_runs(pos):
    """[(state, length), ...] in order, alternating by construction."""
    if len(pos) == 0:
        return []
    edges = np.flatnonzero(np.diff(pos)) + 1
    return [(int(seg[0]), int(len(seg))) for seg in np.split(pos, edges)]


def schedule_invariants(pos):
    runs = schedule_runs(pos)
    return {
        "total_bars": int(len(pos)),
        "time_in_market": int(pos.sum()),
        "n_long_blocks": sum(1 for s, _ in runs if s == 1),
        "n_flat_blocks": sum(1 for s, _ in runs if s == 0),
        "long_durations": tuple(sorted(l for s, l in runs if s == 1)),
        "flat_durations": tuple(sorted(l for s, l in runs if s == 0)),
        "state_sequence": tuple(s for s, _ in runs),
    }


def shadow_schedule(pos, rng):
    """Randomise timing while preserving trade count exactly.

    The alternating state sequence is held FIXED and only the run *lengths* are
    permuted within their own state -- long lengths among long runs, flat
    lengths among flat runs. Because the sequence of states never changes,
    equal-state runs can never become adjacent and merge, so the number of long
    blocks (and therefore the number of trades) is preserved exactly, along with
    total bars, time in market, and both duration multisets. Only the boundaries
    move, which is what makes the returns depend on the new timing.
    """
    runs = schedule_runs(pos)
    long_len = [l for s, l in runs if s == 1]
    flat_len = [l for s, l in runs if s == 0]
    perm_long = [long_len[i] for i in rng.permutation(len(long_len))] if long_len else []
    perm_flat = [flat_len[i] for i in rng.permutation(len(flat_len))] if flat_len else []

    out, li, fi = [], 0, 0
    for state, _ in runs:
        if state == 1:
            out.append(np.ones(perm_long[li], dtype=np.int8)); li += 1
        else:
            out.append(np.zeros(perm_flat[fi], dtype=np.int8)); fi += 1
    return np.concatenate(out) if out else pos.copy()


def signals_from_schedule(pos, index):
    d = np.diff(pos.astype(np.int8), prepend=0)
    return (pd.Series(d == 1, index=index, dtype=bool),
            pd.Series(d == -1, index=index, dtype=bool))


def boruta_shadow_test(ctx, member_idx, real_oos_sharpe, rng, logic,
                       collect_checks=None):
    """Shadow portfolios over the OOS (val) window, run against real prices.

    The original notebook shuffled the *values* of the OOS return vector, which
    leaves mean and standard deviation untouched -- every shadow reproduced the
    real Sharpe to floating-point noise and the score was meaningless. Here the
    timing changes and the trade count is preserved exactly.

    Boruta_Score = 100 * (# shadows with Sharpe below the real OOS Sharpe) / N

    The test operates on the ensemble's execution-ready long/flat schedule, so
    it is logic-agnostic: `logic` only decides which schedule is produced.
    """
    entries, exits = ensemble_signals(ctx, member_idx, "oos", logic)
    val_close = ctx["windows"]["oos"][1]["Close"]
    idx = val_close.index
    ann = ctx["ann"]

    pos = position_schedule(entries, exits)
    real_inv = schedule_invariants(pos)

    long_len = [l for s, l in schedule_runs(pos) if s == 1]
    flat_len = [l for s, l in schedule_runs(pos) if s == 0]
    degenerate = len(set(long_len)) < 2 and len(set(flat_len)) < 2
    if real_inv["n_long_blocks"] < 1 or degenerate:
        return {"Boruta_Score": np.nan, "n_shuffles": 0, "shadow_mean": np.nan,
                "shadow_std": np.nan, "shadow_p95": np.nan,
                "n_long_blocks": real_inv["n_long_blocks"],
                "trade_count_parity": True, "time_in_market_parity": True,
                "note": "shadow space is degenerate (no varied run lengths to permute)"}

    shadow_sharpes = []
    for _ in range(BORUTA_SHUFFLES):
        shadow_pos = shadow_schedule(pos, rng)
        inv = schedule_invariants(shadow_pos)

        # --- invariants every shadow must satisfy --------------------------
        assert inv["total_bars"] == real_inv["total_bars"], "shadow changed total bars"
        assert inv["time_in_market"] == real_inv["time_in_market"], \
            "shadow changed time in market"
        assert inv["n_long_blocks"] == real_inv["n_long_blocks"], \
            "shadow changed the number of long blocks (trade count)"
        assert inv["long_durations"] == real_inv["long_durations"], \
            "shadow changed the multiset of long-run durations"
        assert inv["flat_durations"] == real_inv["flat_durations"], \
            "shadow changed the multiset of flat-run durations"
        assert inv["state_sequence"] == real_inv["state_sequence"], \
            "shadow changed the alternating state sequence"

        s_ent, s_exi = signals_from_schedule(shadow_pos, idx)
        s_pf = ensemble_portfolio(s_ent, s_exi, val_close)
        shadow_sharpes.append(sharpe(s_pf.returns(), ann))
        if collect_checks is not None:
            collect_checks.append({"trades": int(len(s_pf.trades)),
                                   "time_in_market": inv["time_in_market"],
                                   "n_long_blocks": inv["n_long_blocks"]})

    sh = np.asarray(shadow_sharpes, dtype=float)
    # Guard against the original's bug ever coming back.
    if np.isfinite(sh).sum() >= 2:
        assert np.nanstd(sh) > 0, (
            "STOP -- shadow Sharpes have zero variance; timing is not being "
            "randomised (this is the original notebook's bug).")
    beaten = int((real_oos_sharpe > sh).sum())
    return {
        "Boruta_Score": round(beaten / BORUTA_SHUFFLES * 100, 1),
        "n_shuffles": int(sh.size),
        "shadow_mean": float(np.nanmean(sh)),
        "shadow_std": float(np.nanstd(sh)),
        "shadow_p95": float(np.nanpercentile(sh, 95)),
        "n_long_blocks": real_inv["n_long_blocks"],
        "trade_count_parity": True,
        "time_in_market_parity": True,
        "note": "",
    }


def boruta_flag(score):
    """Original interpretation: >=80 strong, 60-79 acceptable, <60 weak."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return "n/a"
    if score >= 80:
        return "STRONG"
    if score >= 60:
        return "ACCEPTABLE"
    return "WEAK"



def logic_combos(member_names, logic):
    """The candidate index tuples for one logic over the selected universe."""
    return universe_combos(member_names, logic)


def _join(logic):
    return " AND " if logic == "AND_STATE" else " OR "


def run_ticker_logic(ctx, logic, verbose=True):
    """One ticker, one logic: evaluate every ensemble, rank on IS, Boruta the top."""
    t0 = time.time()
    ticker, n = ctx["ticker"], len(ctx["members"])
    member_names = [m["strategy"] for m in ctx["members"]]

    # A logic this ticker cannot form a single ensemble for is NOT_APPLICABLE:
    # reported explicitly, never counted as a failure, never fabricated around.
    if not logic_applicable(n, logic):
        if verbose:
            print(f"  {logic:<10} NOT_APPLICABLE -- {n} selected candidate(s), "
                  f"{logic} needs at least {min(LOGIC_SIZES[logic])}")
        return {"ticker": ticker, "logic": logic, "status": "NOT_APPLICABLE",
                "reason": (f"{n} selected candidate(s) for this ticker; {logic} admits "
                           f"sizes {list(LOGIC_SIZES[logic])} so no ensemble exists"),
                "n_candidates": n, "n_ensembles": 0, "n_top": 0,
                "shadow_std_min": None, "shadow_std_max": None,
                "shadow_checks": [], "all_ensembles": [], "top": [],
                "duration_seconds": round(time.time() - t0, 2)}

    combos = logic_combos(member_names, logic)
    expected = n_ensembles_for(member_names, logic)
    assert len(combos) == expected, \
        f"{ticker}/{logic}: {len(combos)} combos, expected {expected}"
    assert all(len(set(c)) == len(c) for c in combos), \
        f"{ticker}/{logic}: a generated ensemble repeats a strategy"

    sep = _join(logic)
    rows, combo_failures = [], []
    for idx in combos:
        try:
            m = evaluate_ensemble(ctx, idx, logic)
        except Exception as exc:
            # Reported, but never tolerated: a partial candidate search must not
            # be allowed to look like a complete one.
            combo_failures.append({"idx": idx,
                                   "members": [ctx["members"][i]["strategy"] for i in idx],
                                   "error": f"{type(exc).__name__}: {exc}"})
            print(f"  !! {ticker}/{logic} combo {idx} failed: {type(exc).__name__}: {exc}")
            continue
        rows.append({
            "ticker": ticker,
            "logic": logic,
            "ensemble": sep.join(ctx["members"][i]["strategy"] for i in idx),
            "ensemble_detail": sep.join(ctx["members"][i]["label"] for i in idx),
            "members": [{"strategy": ctx["members"][i]["strategy"],
                         "params": ctx["members"][i]["params_dict"]} for i in idx],
            "n_strategies": len(idx),
            **m, "_idx": idx,
        })

    # ---- fail closed: the search space must be COMPLETE before anything is
    # ranked. An official experiment may not silently drop combinations, so a
    # single failure fails the whole (ticker, logic).
    if combo_failures:
        raise RuntimeError(
            f"{ticker}/{logic}: {len(combo_failures)} of {expected} ensemble "
            f"combinations failed -- "
            + "; ".join(f"{f['members']} {f['error']}" for f in combo_failures[:3])
            + ("; ..." if len(combo_failures) > 3 else ""))
    assert len(rows) == expected, \
        f"{ticker}/{logic}: {len(rows)} evaluated, expected {expected}"

    # ---- rank by IS_Sharpe; only this logic's Top N reach Boruta. Never OOS.
    rows.sort(key=lambda r: r["IS_Sharpe"], reverse=True)
    top = rows[:TOP_N_BORUTA]
    rng = np.random.default_rng(RANDOM_SEED)      # fresh per (ticker, logic)
    shadow_checks = []
    for r in top:
        shadow = boruta_shadow_test(ctx, r["_idx"], r["_oos_sharpe_raw"], rng, logic,
                                    collect_checks=shadow_checks)
        r.update({"Boruta_Score": shadow["Boruta_Score"],
                  "Boruta_Flag": boruta_flag(shadow["Boruta_Score"]),
                  "shadow_mean": shadow["shadow_mean"],
                  "shadow_std": shadow["shadow_std"],
                  "shadow_p95": shadow["shadow_p95"],
                  "shadow_long_blocks": shadow["n_long_blocks"],
                  "shadow_note": shadow["note"]})
    for r in rows:
        r.pop("_oos_sharpe_raw", None)

    stds = [r["shadow_std"] for r in top if np.isfinite(r.get("shadow_std", np.nan))]
    if verbose:
        size_txt = (f"C({n},1..3)" if logic == "OR_EVENT" else f"C({n},{AND_SIZE})")
        print(f"  {logic:<10} {len(rows):>4} ensembles ({size_txt} = {expected})"
              f" | top-{len(top)} shadowed"
              + (f" | shadow std {min(stds):.4f}-{max(stds):.4f}" if stds else " | no varied shadows")
              + (f" | best IS {top[0]['IS_Sharpe']:.4f}  {top[0]['ensemble']}" if top else "")
              + f" | {time.time() - t0:.1f}s")

    return {"ticker": ticker, "logic": logic, "status": "OK",
            "n_candidates": n, "n_ensembles": len(rows), "n_top": len(top),
            "shadow_std_min": float(min(stds)) if stds else None,
            "shadow_std_max": float(max(stds)) if stds else None,
            "shadow_checks": shadow_checks,
            "all_ensembles": rows, "top": top,
            "duration_seconds": round(time.time() - t0, 2)}


def apply_quality_filter(df, verbose=True):
    """All conditions in AND, using the configured values (not the original
    notebook's stale docstring, which quoted 0.9 / 40% / 2.5).

    OOS metrics determine eligibility alongside the minimum IS Sharpe. The
    leaderboard ranks survivors by IS Sharpe. The shadow score is diagnostic."""
    n_total = len(df)
    masks = {}
    masks[f"IS_Sharpe >= {FILTER_IS_SHARPE_MIN}"] = df["IS_Sharpe"] >= FILTER_IS_SHARPE_MIN
    masks[f"OOS_Sharpe >= {FILTER_OOS_SHARPE_MIN}"] = df["OOS_Sharpe"] >= FILTER_OOS_SHARPE_MIN
    masks[f"OOS_WinRate >= {FILTER_WINRATE_MIN * 100:.0f}%"] = df["OOS_WinRate"].fillna(0) >= FILTER_WINRATE_MIN
    masks[f"OOS_ProfitFactor >= {FILTER_PF_MIN}"] = df["OOS_ProfitFactor"].fillna(0) >= FILTER_PF_MIN
    masks[f"OOS_Trades >= {MIN_OOS_TRADES}"] = df["OOS_Trades"] >= MIN_OOS_TRADES
    safe_is = df["IS_Sharpe"].replace(0, np.nan)
    delta = (df["OOS_Sharpe"] - df["IS_Sharpe"]) / safe_is.abs()
    masks[f"Sharpe delta within +-{FILTER_SHARPE_DELTA_MAX * 100:.0f}%"] = delta.between(
        -FILTER_SHARPE_DELTA_MAX, FILTER_SHARPE_DELTA_MAX)
    masks["no unrealistic metrics (OOS)"] = ~(
        (df["OOS_WinRate"].fillna(0) >= 0.99) | (df["OOS_ProfitFactor"].fillna(0) > 50))

    combined = pd.Series(True, index=df.index)
    if verbose:
        print("-" * 70)
        print("  POST-BORUTA QUALITY FILTER")
        print("-" * 70)
    for name, mask in masks.items():
        combined &= mask
        if verbose:
            print(f"  {name:<34} pass: {int(mask.sum()):>5} / {n_total}")
    if verbose:
        print("-" * 70)
        print(f"  pass all filters: {int(combined.sum())}  ({n_total - int(combined.sum())} removed)")
        print("-" * 70)

    out = df[combined].copy()
    if not out.empty:
        safe = out["IS_Sharpe"].replace(0, np.nan)
        out["Sharpe_Delta"] = ((out["OOS_Sharpe"] - out["IS_Sharpe"]) / safe.abs() * 100).round(1)
    return out


def build_leaderboard(per_ticker, logic, verbose=True):
    """One logic's leaderboard. Only that logic's Top-N Boruta-tested ensembles
    are eligible, and only that logic's candidates are ever considered."""
    scored = [r for t in per_ticker
              for r in ((per_ticker[t].get("by_logic") or {}).get(logic) or {}).get("top", [])]
    if not scored:
        # Same arity as every other path: (results_df, leaderboard, passed).
        empty = pd.DataFrame()
        return empty, empty.copy(), empty.copy()
    results_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_idx"} for r in scored])
    assert set(results_df["logic"].unique()) <= {logic}, \
        f"STOP -- {logic} leaderboard input contains rows from another logic"
    filtered = apply_quality_filter(results_df, verbose=verbose)
    if filtered.empty:
        if verbose:
            print(f"  no {logic} ensemble passes the quality filter.")
        return results_df, filtered, filtered

    leaderboard = (filtered
                   .sort_values("IS_Sharpe", ascending=False)
                   .groupby("ticker", sort=False)
                   .head(1)
                   .sort_values("IS_Sharpe", ascending=False)
                   .reset_index(drop=True))
    return results_df, leaderboard, filtered


def sens_level(deg_pct):
    a = abs(deg_pct)
    if a >= SENS_HIGH:
        return "HIGH"
    if a >= SENS_MED:
        return "MED"
    return "LOW"


def axis_neighbours(strategy, params, spec):
    """{param_name: (variant_below, variant_above)} from notebook 01's allowed
    variants, each the closest to base -/+ SENS_STEPS."""
    names = PARAM_NAMES[strategy]
    variants = sensitivity_variants(strategy, params, spec)
    out = {}
    for axis, name in enumerate(names):
        same_axis = [v for v in variants
                     if all(v[j] == params[j] for j in range(len(params)) if j != axis)
                     and v[axis] != params[axis]]
        below = [v for v in same_axis if v[axis] < params[axis]]
        above = [v for v in same_axis if v[axis] > params[axis]]
        pick_lo = min(below, key=lambda v: abs(v[axis] - (params[axis] - SENS_STEPS))) if below else None
        pick_hi = min(above, key=lambda v: abs(v[axis] - (params[axis] + SENS_STEPS))) if above else None
        if pick_lo is not None or pick_hi is not None:
            out[name] = (pick_lo, pick_hi)
    return out


def ensemble_sensitivity(ticker, leader_row, logic, ctx=None, verbose=True):
    ctx = prepare_ticker(ticker) if ctx is None else ctx
    base_oos = float(leader_row["OOS_Sharpe"])
    member_names = [m["strategy"] for m in leader_row["members"]]
    slots = [i for i, m in enumerate(ctx["members"]) if m["strategy"] in member_names]
    assert len(slots) == len(member_names), \
        f"{ticker}/{logic}: could not locate every winning member in the context"

    if verbose:
        print(f"\n{ticker}  |  [{logic}]  {leader_row['ensemble']}")
        print(f"      base OOS Sharpe: {base_oos:.4f}")
        print(f"      {'strategy':<16}{'param':<16}{'OOS -d':>10}{'OOS +d':>10}"
              f"{'worst deg%':>12}  level")
        print("      " + "-" * 70)

    detail = []
    for slot in slots:
        member = ctx["members"][slot]
        strategy, params = member["strategy"], member["params"]
        spec = STRATEGIES[strategy]
        for name, (lo, hi) in axis_neighbours(strategy, params, spec).items():
            sharpes = {}
            for tag, variant in (("minus", lo), ("plus", hi)):
                if variant is None:
                    sharpes[tag] = np.nan
                    continue
                saved = member["raw"]
                try:
                    # recompute this member's raw signals on every window
                    member["raw"] = {
                        k: get_signals(strategy, variant, ctx["windows"][k][0],
                                       cache=ctx["caches"][k])
                        for k in ctx["windows"]}
                    m = evaluate_ensemble(ctx, tuple(slots), logic)
                    sharpes[tag] = float(m["OOS_Sharpe"])
                except Exception:
                    sharpes[tag] = np.nan
                finally:
                    member["raw"] = saved
            degs = [(s - base_oos) / abs(base_oos) * 100
                    for s in (sharpes["plus"], sharpes["minus"])
                    if not np.isnan(s) and base_oos != 0]
            worst = min(degs) if degs else np.nan
            level = sens_level(worst) if not np.isnan(worst) else "N/A"
            if verbose:
                print(f"      {strategy:<16}{name:<16}"
                      f"{sharpes['minus']:>10.4f}{sharpes['plus']:>10.4f}"
                      f"{worst:>11.1f}%  {level}")
            detail.append({
                "strategy": strategy, "param": name,
                "value_minus": None if lo is None else params_to_dict(strategy, lo)[name],
                "value_base": params_to_dict(strategy, params)[name],
                "value_plus": None if hi is None else params_to_dict(strategy, hi)[name],
                "sh_minus": None if np.isnan(sharpes["minus"]) else round(sharpes["minus"], 4),
                "sh_plus": None if np.isnan(sharpes["plus"]) else round(sharpes["plus"], 4),
                "max_deg": None if np.isnan(worst) else round(worst, 1),
                "level": level,
            })

    n_high = sum(1 for d in detail if d["level"] == "HIGH")
    n_med = sum(1 for d in detail if d["level"] == "MED")
    return {"ensemble": leader_row["ensemble"], "logic": logic,
            "base_oos_sharpe": base_oos,
            "Sens_Score": f"{n_high}/{len(detail)} HIGH",
            "Sens_Global": "HIGH" if n_high else ("MED" if n_med else "LOW"),
            "Sens_Detail": detail}


def run_final_sensitivity(leaderboard, logic, verbose=True):
    """One logic's winners, each re-evaluated under that same logic."""
    out = {}
    if leaderboard is None or leaderboard.empty:
        print(f"no {logic} leaderboard -- sensitivity skipped")
        return out
    print("=" * 100)
    print(f"FINAL SENSITIVITY [{logic}] -- winning ensemble per ticker (diagnostic only)")
    print("=" * 100)
    for _, row in leaderboard.iterrows():
        assert row.get("logic") == logic, \
            f"STOP -- {row['ticker']} row carries logic {row.get('logic')} in the {logic} leaderboard"
        try:
            out[row["ticker"]] = ensemble_sensitivity(row["ticker"], row, logic, verbose=verbose)
        except Exception as exc:
            print(f"  !! {row['ticker']}/{logic}: {type(exc).__name__}: {exc}")
    print(f"\nsensitivity summary [{logic}]")
    for t, s in sorted(out.items()):
        print(f"  {t:<10} {s['Sens_Score']:>12}   [{s['Sens_Global']}]")
    return out
