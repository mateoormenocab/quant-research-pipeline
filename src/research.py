"""Research runner: one (ticker, strategy) study from grid search to sensitivity.

Same steps and rules as the original notebook's run_job(), without the
overnight-run plumbing (resume, atomic saves, progress bars):

    grid search on IS -> rank by IS Sharpe -> top 5 -> OOS check of those 5
    -> sensitivity -> hand-off built from IS information only
"""
import time

import pandas as pd

from .backtest import (data_fingerprint, evaluate_is, evaluate_is_single,
                       evaluate_oos, load_data, make_windows, metric_dict,
                       run_sensitivity)
from .settings import MIN_TRADES_PER_YEAR, STRATEGIES, TOP_N_IS, WARMUP_BARS
from .strategies import (IndicatorCache, get_combinations, max_lookback,
                         param_label, params_from_dict, params_to_dict)


def run_research(ticker, strategy, data=None):
    """Run the full individual study for one strategy on one asset.

    Returns (result, handoff). `handoff` is what the ensemble stage receives:
    the in-sample winner and its in-sample metrics, nothing from OOS.
    """
    spec = STRATEGIES[strategy]
    t0 = time.time()
    df = data if data is not None else load_data(ticker)[0]
    w = make_windows(df)

    # 1. Candidate parameters
    if spec["mode"] == "grid":
        combos = get_combinations(strategy, spec["grid"])
        expected = spec.get("expected_combinations")
        if expected is not None and len(combos) != expected:
            raise RuntimeError(f"{strategy}: {len(combos)} combinations, expected {expected}")
    else:
        combos = [params_from_dict(strategy, spec["params"])]
    if max(max_lookback(strategy, p) for p in combos) > WARMUP_BARS:
        raise RuntimeError(f"{strategy}: an indicator needs more history than WARMUP_BARS")

    # 2. Grid search on the in-sample window only
    is_cache = IndicatorCache(w["train"])
    grid = evaluate_is(strategy, combos, w, cache=is_cache)
    if spec["mode"] == "fixed" and grid.empty:
        grid = pd.DataFrame([{"params": combos[0],
                              **evaluate_is_single(strategy, combos[0], w, cache=is_cache)}])
    if grid.empty:
        return {"ticker": ticker, "strategy": strategy, "status": "NO_CANDIDATES",
                "n_combinations": len(combos),
                "note": f"no combination reached {MIN_TRADES_PER_YEAR} trades/year in-sample"}, None

    # 3. Rank by in-sample Sharpe and keep the top 5
    grid = grid.sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)
    best_is = grid.iloc[0]

    # 4. Out-of-sample check of exactly those 5 (diagnostic, selects nothing)
    oos_cache = IndicatorCache(w["val_seed"])
    top5 = []
    for rank, (_, row) in enumerate(grid.head(TOP_N_IS).iterrows(), 1):
        p = tuple(row["params"])
        m_oos = evaluate_oos(strategy, p, w, cache=oos_cache)
        is_sh = row["sharpe_ratio"]
        top5.append({
            "is_rank": rank,
            "label": param_label(strategy, p),
            "params": params_to_dict(strategy, p),
            "is_metrics": metric_dict(row),
            "oos_metrics": metric_dict(m_oos),
            "sharpe_degradation_pct": ((m_oos["sharpe_ratio"] - is_sh) / abs(is_sh) * 100) if is_sh else None,
        })

    # 5. Sensitivity around the strongest OOS candidate (diagnostic only)
    best_oos = max(top5, key=lambda c: c["oos_metrics"]["sharpe_ratio"])
    sensitivity = run_sensitivity(strategy, params_from_dict(strategy, best_oos["params"]), w, spec,
                                  best_oos["is_metrics"]["sharpe_ratio"],
                                  best_oos["oos_metrics"]["sharpe_ratio"])

    result = {
        "ticker": ticker,
        "strategy": strategy,
        "status": "SUCCESS",
        "n_combinations": len(combos),
        "n_candidates_after_filter": int(len(grid)),
        "data": data_fingerprint(df),
        "windows": {
            "in_sample": [str(w["train_eval"].index[0].date()), str(w["train_eval"].index[-1].date())],
            "out_of_sample": [str(w["val"].index[0].date()), str(w["val"].index[-1].date())],
        },
        "best_is_label": param_label(strategy, tuple(best_is["params"])),
        "best_is_metrics": metric_dict(best_is),
        "top5_is": top5,
        "sensitivity": sensitivity,
        "grid": grid,
        "duration_seconds": round(time.time() - t0, 1),
    }
    handoff = {
        "ticker": ticker,
        "strategy": strategy,
        "best_params": params_to_dict(strategy, tuple(best_is["params"])),
        "is_metrics": metric_dict(best_is),
        "selected_by": "IS_SHARPE_ONLY",
    }
    return result, handoff


def backtest_windows(strategy, params, data):
    """Backtest one parameter set on the IS and OOS windows, next to buy & hold.

    Same windows, warmup, costs and timing as the research (and as the original
    notebook's diagnostic figure). Returns vectorbt portfolios.
    """
    import vectorbt as vbt

    from .backtest import run_portfolio, shift_for_execution
    from .settings import FEES, FREQ, INIT_CASH, SLIPPAGE
    from .strategies import get_signals

    w = make_windows(data)
    out = {}
    for name, indicator_window, eval_window in (("is", w["train"], w["train_eval"]),
                                                ("oos", w["val_seed"], w["val"])):
        entries, exits = get_signals(strategy, params, indicator_window)
        out[name] = run_portfolio(eval_window["Close"],
                                  shift_for_execution(entries, indicator_window.index).iloc[WARMUP_BARS:],
                                  shift_for_execution(exits, indicator_window.index).iloc[WARMUP_BARS:], FREQ)
        out[f"{name}_buy_hold"] = vbt.Portfolio.from_holding(eval_window["Close"], init_cash=INIT_CASH,
                                                             fees=FEES, slippage=SLIPPAGE, freq=FREQ)
    out["windows"] = w
    return out


def economic_metrics(portfolio, windows):
    """The research metric set for one portfolio, in the original engine's definitions."""
    from .backtest import extract_metrics, sample_years
    from .settings import FREQ

    years = sample_years(len(portfolio.wrapper.index), windows["trading_days_per_year"])
    return extract_metrics(portfolio, 1, years, FREQ, windows["year_freq"])[0]
