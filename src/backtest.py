"""Backtest engine: data, the warmup-aware IS/OOS split, the backtest and its metrics.

Based on the original research notebook. Costs, timing (signal at t,
trade at t+1), warmup handling and the 252/365-day calendar are unchanged.
"""
import time

import numpy as np
import pandas as pd
import vectorbt as vbt
import yfinance as yf

from .settings import (BATCH_SIZE, DATA_DIR, FEES, FREQ, INIT_CASH, INTERVAL,
                       MIN_TRADES_PER_YEAR, SLIPPAGE, START_DATE, TRAIN_RATIO,
                       USE_DATA_CACHE, WARMUP_BARS)
from .strategies import (IndicatorCache, PARAM_NAMES, get_signals, is_valid_combo,
                         max_lookback, params_to_dict)

# ============================================================================
# ENGINE -- data, warmup-aware split, backtest, metrics, grid / OOS / sensitivity
# ----------------------------------------------------------------------------
# Every convention here is lifted from TEMA-TEMPLATE_adjusted6_warmup.ipynb and
# must not be "tidied up": costs, freq/year_freq, the 252 vs 365 rule, the
# minimum-trades filter, the shift(1) timing and the warmup slicing are the
# contract this project is audited against.
# ============================================================================

# Metric set reported for every backtest, IS and OOS alike.
METRIC_KEYS = (
    "total_return", "annualized_return", "max_drawdown", "volatility",
    "sharpe_ratio", "sortino_ratio", "ulcer_index", "total_trades", "win_rate",
    "profit_factor", "expectancy", "avg_win_amount", "avg_loss_amount",
    "payoff_ratio", "winning_streak", "losing_streak", "trades_per_year",
)


def to_py(value):
    """numpy scalar -> plain Python, so results serialise as JSON numbers."""
    return value.item() if isinstance(value, np.generic) else value


def metric_dict(source):
    """METRIC_KEYS pulled out of a dict or a DataFrame row, JSON-clean."""
    return {k: to_py(source[k]) for k in METRIC_KEYS}


# ---------------------------------------------------------------- data -----

def load_data(ticker):
    """Adjusted daily OHLCV. Cached under data/ so an overnight run and a later
    re-run see identical bars."""
    cache_file = DATA_DIR / f"{ticker.replace('/', '_')}.csv"
    if USE_DATA_CACHE and cache_file.exists():
        # float_precision="round_trip" is required: pandas' default C parser is
        # not correctly rounded and drifts by 1 ULP, so a cached re-run would
        # not see bit-identical prices to the run that wrote the cache.
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True,
                         float_precision="round_trip")
        source = "cache"
    else:
        raw = yf.download(ticker, start=START_DATE, interval=INTERVAL, progress=False)
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        if USE_DATA_CACHE:
            df.to_csv(cache_file, float_format="%.17g")
        source = "yfinance"
    df = df.dropna(subset=["Close", "High", "Low"]).astype(float)
    df.index = pd.DatetimeIndex(df.index)
    df.index.name = "Date"
    return df, source


def data_fingerprint(df):
    return {
        "bars": int(len(df)),
        "first_date": str(df.index[0].date()),
        "last_date": str(df.index[-1].date()),
        "last_close": round(float(df["Close"].iloc[-1]), 8),
    }


def make_windows(df):
    """Warmup-aware 60/40 split, exactly as in the template.

    IS : indicators see all of train; P&L is measured only after WARMUP_BARS.
    OOS: indicators are seeded with the last WARMUP_BARS bars of train (strictly
         past data -> no look-ahead, identical to live deployment), so the full
         validation window is evaluable with converged indicators from bar one.
    """
    close = df["Close"]
    split_idx = int(len(close) * TRAIN_RATIO)
    if split_idx <= 2 * WARMUP_BARS:
        raise RuntimeError(
            f"Training set ({split_idx} bars) too short for WARMUP_BARS={WARMUP_BARS}")

    calendar_days = max((close.index[-1] - close.index[0]).days, 1)
    bars_per_year = len(close) / (calendar_days / 365.25)
    is_24_7 = bars_per_year > 330
    trading_days = 365 if is_24_7 else 252

    w = {
        "split_idx": split_idx,
        "train": df.iloc[:split_idx],                     # IS indicator window
        "val": df.iloc[split_idx:],                       # OOS evaluation window
        "val_seed": df.iloc[split_idx - WARMUP_BARS:],    # warmup prefix + OOS
        "full": df,
        "bars_per_year": bars_per_year,
        "is_24_7": is_24_7,
        "trading_days_per_year": trading_days,
        "year_freq": f"{trading_days}D",
        "market_label": "crypto (365-day)" if is_24_7 else "stock (252-day)",
    }
    w["train_eval"] = w["train"].iloc[WARMUP_BARS:]       # IS P&L window
    return w


def sample_years(n_bars, trading_days):
    return max(n_bars / trading_days, 1e-9)


# ------------------------------------------------------------- signals -----

def shift_for_execution(raw, index):
    """Signal observed at t -> shift(1) -> execution at t+1. NaN becomes False."""
    s = raw.shift(1)
    return pd.Series(np.where(s.isna(), False, s), index=index, dtype=bool)


def build_signal_frame(strategy, combos, data, cache=None):
    """Execution-ready (already shifted) entries/exits, one column per combo."""
    c = cache if cache is not None else IndicatorCache(data)
    entries, exits = [], []
    for params in combos:
        e_raw, x_raw = get_signals(strategy, params, data, cache=c)
        entries.append(shift_for_execution(e_raw, c.index))
        exits.append(shift_for_execution(x_raw, c.index))
    return pd.DataFrame(entries).T, pd.DataFrame(exits).T


# ------------------------------------------------------------ backtest -----

def run_portfolio(eval_close, entries_eval, exits_eval, freq):
    return vbt.Portfolio.from_signals(
        close=eval_close,
        entries=entries_eval,
        exits=exits_eval,
        init_cash=INIT_CASH,
        fees=FEES,
        slippage=SLIPPAGE,
        freq=freq,
    )


def _trade_returns_by_col(pf, n_cols):
    """Per-column trade returns, read straight off the trade records."""
    rec = pf.trades.records_arr
    cols = np.asarray(rec["col"])
    rets = np.asarray(rec["return"])
    return [rets[cols == i] for i in range(n_cols)]


def _streaks(tr):
    """(longest winning streak, longest losing streak) over a trade-return run."""
    best_w = best_l = cur_w = cur_l = 0
    for r in tr:
        if r > 0:
            cur_w += 1; cur_l = 0
        elif r < 0:
            cur_l += 1; cur_w = 0
        else:
            cur_w = cur_l = 0
        best_w = max(best_w, cur_w); best_l = max(best_l, cur_l)
    return best_w, best_l


def extract_metrics(pf, n_cols, years, freq, year_freq):
    """Template metric set, computed for every column of a batched portfolio."""
    total_returns = np.atleast_1d(np.asarray(pf.total_return(), dtype=float))
    ann_returns = np.atleast_1d(np.asarray(pf.annualized_return(freq=freq, year_freq=year_freq), dtype=float))
    max_dds = np.atleast_1d(np.asarray(pf.max_drawdown(), dtype=float))
    vols = np.atleast_1d(np.asarray(pf.annualized_volatility(freq=freq, year_freq=year_freq), dtype=float))
    sharpes = np.atleast_1d(np.asarray(pf.sharpe_ratio(freq=freq, year_freq=year_freq), dtype=float))
    sortinos = np.atleast_1d(np.asarray(pf.sortino_ratio(freq=freq, year_freq=year_freq), dtype=float))

    # Ulcer index, computed one contiguous column at a time. Reducing a 2-D
    # block instead would make the result depend on how many other combinations
    # happened to share the batch (float summation is not associative), and a
    # per-column metric must not depend on its neighbours.
    rets_arr = np.asarray(pf.returns(), dtype=float)
    if rets_arr.ndim == 1:
        rets_arr = rets_arr.reshape(-1, 1)
    ulcers = np.empty(n_cols, dtype=float)
    for i in range(n_cols):
        r = np.ascontiguousarray(rets_arr[:, i])
        cum = np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(cum)
        d = (cum - peak) / peak
        ulcers[i] = np.sqrt(np.nanmean(d * d))

    profit_factors = np.atleast_1d(np.asarray(pf.trades.profit_factor(), dtype=float))
    trade_rets = _trade_returns_by_col(pf, n_cols)

    out = []
    for i in range(n_cols):
        tr = trade_rets[i]
        n_trades = int(tr.size)
        win_rate = np.nan
        expectancy = avg_win = avg_loss = 0.0
        win_streak = loss_streak = 0
        if n_trades > 0:
            pos, neg = tr[tr > 0], tr[tr < 0]
            win_rate = (len(pos) / n_trades) * 100.0
            expectancy = float(tr.mean())
            avg_win = float(pos.mean()) if len(pos) else 0.0
            avg_loss = float(abs(neg.mean())) if len(neg) else 0.0
            win_streak, loss_streak = _streaks(tr)
        payoff = (avg_win / avg_loss) if avg_loss != 0.0 else np.inf
        out.append({
            "total_return": float(total_returns[i]),
            "annualized_return": float(ann_returns[i]),
            "max_drawdown": float(max_dds[i]),
            "volatility": float(vols[i]),
            "sharpe_ratio": float(sharpes[i]),
            "sortino_ratio": float(sortinos[i]),
            "ulcer_index": float(ulcers[i]),
            "total_trades": n_trades,
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factors[i]),
            "expectancy": float(expectancy),
            "avg_win_amount": float(avg_win),
            "avg_loss_amount": float(avg_loss),
            "payoff_ratio": float(payoff),
            "winning_streak": int(win_streak),
            "losing_streak": int(loss_streak),
            "trades_per_year": n_trades / years,
        })
    return out


def evaluate_is(strategy, combos, w, cache=None, batch_size=BATCH_SIZE, progress=None):
    """Batched IS grid evaluation. Returns one row per combo that clears the
    MIN_TRADES_PER_YEAR filter (the template's selection filter)."""
    train, train_eval = w["train"], w["train_eval"]
    years = sample_years(len(train_eval), w["trading_days_per_year"])
    c = cache if cache is not None else IndicatorCache(train)
    rows = []
    t0 = time.time()
    for start in range(0, len(combos), batch_size):
        batch = combos[start:start + batch_size]
        e_df, x_df = build_signal_frame(strategy, batch, train, cache=c)
        pf = run_portfolio(train_eval["Close"],
                           e_df.iloc[WARMUP_BARS:], x_df.iloc[WARMUP_BARS:], FREQ)
        mets = extract_metrics(pf, len(batch), years, FREQ, w["year_freq"])
        for params, m in zip(batch, mets):
            if m["trades_per_year"] < MIN_TRADES_PER_YEAR:
                continue
            rows.append({"params": params, **m})
        if progress is not None:
            progress(start + len(batch), len(combos), time.time() - t0, len(rows))
    return pd.DataFrame(rows)


def evaluate_oos(strategy, params, w, cache=None):
    """Single-combination OOS run, warm-started from the tail of train."""
    val_seed, val = w["val_seed"], w["val"]
    c = cache if cache is not None else IndicatorCache(val_seed)
    e_raw, x_raw = get_signals(strategy, params, val_seed, cache=c)
    e = shift_for_execution(e_raw, val_seed.index).iloc[WARMUP_BARS:]
    x = shift_for_execution(x_raw, val_seed.index).iloc[WARMUP_BARS:]
    pf = run_portfolio(val["Close"], e, x, FREQ)
    years = sample_years(len(val), w["trading_days_per_year"])
    return extract_metrics(pf, 1, years, FREQ, w["year_freq"])[0]


def evaluate_is_single(strategy, params, w, cache=None):
    """Single-combination IS run (used by sensitivity), no trades filter."""
    train, train_eval = w["train"], w["train_eval"]
    c = cache if cache is not None else IndicatorCache(train)
    e_raw, x_raw = get_signals(strategy, params, train, cache=c)
    e = shift_for_execution(e_raw, train.index).iloc[WARMUP_BARS:]
    x = shift_for_execution(x_raw, train.index).iloc[WARMUP_BARS:]
    pf = run_portfolio(train_eval["Close"], e, x, FREQ)
    years = sample_years(len(train_eval), w["trading_days_per_year"])
    return extract_metrics(pf, 1, years, FREQ, w["year_freq"])[0]


# ---------------------------------------------------------- sensitivity ----

def sensitivity_variants(strategy, base_params, spec):
    """One-at-a-time neighbours of `base_params`. Diagnostic only: it never
    changes the IS winner and never reaches boruta_input."""
    names = PARAM_NAMES[strategy]
    variants = []

    if strategy == "TEMA":
        # Preserved verbatim from the source notebook: +/-15 around each period,
        # floors of 2/3/4, capped so every EMA stays inside the warmup.
        floors = (2, 3, 4)
        for axis in range(3):
            base = int(base_params[axis])
            lo = max(floors[axis], base - 15)
            hi = min(base + 16, WARMUP_BARS + 1)
            for v in range(lo, hi):
                p = list(base_params); p[axis] = v
                variants.append(tuple(p))
    elif spec["mode"] == "grid":
        # Immediately adjacent grid values, per axis.
        for axis, name in enumerate(names):
            axis_values = list(spec["grid"][name])
            if base_params[axis] not in axis_values:
                continue
            k = axis_values.index(base_params[axis])
            for j in (k - 1, k + 1):
                if 0 <= j < len(axis_values):
                    p = list(base_params); p[axis] = axis_values[j]
                    variants.append(tuple(p))
    else:
        # Fixed strategies: small, explicit, declared perturbations only.
        for axis, name in enumerate(names):
            for v in spec["sensitivity"][name]:
                p = list(base_params); p[axis] = v
                variants.append(tuple(p))

    seen, out = set(), []
    for p in variants:
        if p == tuple(base_params) or p in seen:
            continue
        if not is_valid_combo(strategy, p):
            continue
        if max_lookback(strategy, p) > WARMUP_BARS:
            continue
        seen.add(p); out.append(p)
    return out


def run_sensitivity(strategy, base_params, w, spec, base_is_sharpe, base_oos_sharpe):
    variants = sensitivity_variants(strategy, base_params, spec)
    is_cache = IndicatorCache(w["train"])
    oos_cache = IndicatorCache(w["val_seed"])
    rows = []
    for p in variants:
        try:
            m_is = evaluate_is_single(strategy, p, w, cache=is_cache)
            m_oos = evaluate_oos(strategy, p, w, cache=oos_cache)
        except Exception:
            continue
        rows.append({
            "params": params_to_dict(strategy, p),
            "is_sharpe": m_is["sharpe_ratio"],
            "is_return": m_is["total_return"],
            "is_maxdd": m_is["max_drawdown"],
            "oos_sharpe": m_oos["sharpe_ratio"],
            "oos_return": m_oos["total_return"],
            "oos_maxdd": m_oos["max_drawdown"],
            "oos_trades": m_oos["total_trades"],
        })
    summary = {}
    if rows:
        is_sh = np.array([r["is_sharpe"] for r in rows], dtype=float)
        oos_sh = np.array([r["oos_sharpe"] for r in rows], dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            is_delta = (is_sh - base_is_sharpe) / abs(base_is_sharpe) * 100 if base_is_sharpe else np.full_like(is_sh, np.nan)
            oos_delta = (oos_sh - base_oos_sharpe) / abs(base_oos_sharpe) * 100 if base_oos_sharpe else np.full_like(oos_sh, np.nan)
        summary = {
            "n_variants": len(rows),
            "is_sharpe_min": float(np.nanmin(is_sh)), "is_sharpe_max": float(np.nanmax(is_sh)),
            "oos_sharpe_min": float(np.nanmin(oos_sh)), "oos_sharpe_max": float(np.nanmax(oos_sh)),
            "worst_is_sharpe_delta_pct": float(np.nanmin(is_delta)),
            "worst_oos_sharpe_delta_pct": float(np.nanmin(oos_delta)),
            "flag": "HIGH" if abs(float(np.nanmin(is_delta))) > 40 else "LOW",
        }
    return {"base_params": params_to_dict(strategy, base_params),
            "base_is_sharpe": base_is_sharpe, "base_oos_sharpe": base_oos_sharpe,
            "summary": summary, "variants": rows}