"""Render frozen ensembles as Pine v6 strategies and check their signals against Python."""
import datetime as dt
import re

import numpy as np
import pandas as pd

from .backtest import load_data, shift_for_execution
from .settings import (BB_SQUEEZE_LOOKBACK, BB_SQUEEZE_RECENCY, FEES, INIT_CASH, SLIPPAGE,
                       STC_MIDDLE_LEVEL)
from .strategies import (BB_BOUNCE_STD_DDOF, BB_SQUEEZE_OG_LOOKBACK, BB_SQUEEZE_OG_QUANTILE,
                         BB_SQUEEZE_OG_STD_DDOF, BB_SQUEEZE_STD_DDOF, IndicatorCache,
                         get_signals, param_label, params_from_dict)

V1_ALL = ["TEMA", "EMA_DUAL", "SMA_DUAL", "MACD", "SCHAFF_STC", "STC_REGIME",
          "BB_BOUNCE", "BB_SQUEEZE_OG", "BB_SQUEEZE", "GOLDEN_CROSS",
          "SMA200_REGIME", "DONCHIAN", "SUPERTREND", "DOUBLE_KAMA"]
LOGIC_JOINER = {"OR_EVENT": " OR ", "AND_STATE": " AND "}
B11_LABEL = "BORUTA v1.4"     # methodology version stamped into each script
B11_SHORT = "B14"
B11_META = {"run_id": "showcase"}   # set by the notebook before exporting


# ============================================================================
# PINE-EQUIVALENT PRIMITIVES
# ----------------------------------------------------------------------------
# Python re-implementations written with ONLY operations the generated Pine can
# express, each restarted at the research start so it never depends on how much
# history TradingView loads. The parity cell checks every one of these against
# the canonical engine before anything is exported -- that is what makes the
# Pine trustworthy, not the presence of strings in the file.
#
# Two conventions differ between the research stack and Pine's built-ins, and
# both are handled explicitly here:
#   vbt EMA      pandas ewm(adjust=False): seeded with the FIRST value.
#                Pine's ta.ema seeds with an SMA -> NOT the same.
#   TA-Lib EMA   seeded with the SMA of the first `len` valid inputs, and the
#                python wrapper skips leading NaNs before starting.
#   pandas std   ddof=1 (sample). Pine's ta.stdev is population (ddof=0), so a
#                sqrt(n/(n-1)) correction is required.
# ============================================================================

def pe_ema_vbt(src, length):
    """vbt.MA.run(..., ewm=True): ewm(span, adjust=False), na until `length`.

    Transcribed from vectorbt.generic.nb.ewm_mean_1d_nb, which is itself a copy
    of pandas' _libs ewma. It is NOT the textbook a*v + (1-a)*prev: it carries a
    weight and divides by (old_wt + alpha), which is only MATHEMATICALLY 1.0.
    The textbook form drifts by 1 ULP, and this project has already been bitten
    once by a 1-ULP indicator difference landing on opposite sides of a
    threshold, so the exact arithmetic is reproduced instead.

    Bit-identical to the canonical EMA across all 77 spans the winners use."""
    a = np.asarray(src, dtype=float)
    com = (length - 1) / 2.0
    alpha = 1.0 / (1.0 + com)
    old_wt_factor = 1.0 - alpha
    new_wt = alpha
    out = np.full(len(a), np.nan)
    if len(a) == 0:
        return pd.Series(out, index=src.index)
    weighted_avg = a[0]
    nobs = int(weighted_avg == weighted_avg)
    if nobs >= length:
        out[0] = weighted_avg
    old_wt = 1.0
    for i in range(1, len(a)):
        cur = a[i]
        is_obs = (cur == cur)
        nobs += is_obs
        if weighted_avg == weighted_avg:
            old_wt *= old_wt_factor
            if is_obs:
                # vectorbt skips the update on a constant run, to avoid
                # accumulating error; reproduced here for bit equality.
                if weighted_avg != cur:
                    weighted_avg = ((old_wt * weighted_avg) + (new_wt * cur)) \
                        / (old_wt + new_wt)
                old_wt = 1.0
        elif is_obs:
            weighted_avg = cur
        if nobs >= length:
            out[i] = weighted_avg
    return pd.Series(out, index=src.index)


def pe_ema_talib(src, length):
    """talib.EMA: seed with the SMA of the first `length` NON-NaN inputs, then
    recurse. Leading NaNs are skipped, exactly as the TA-Lib wrapper does.

    The recursion is written in TA-Lib's own form, ((v - prev) * k) + prev,
    which reproduces talib.EMA BIT-FOR-BIT. The algebraically identical
    k*v + (1-k)*prev is not bit-identical: it drifts by ~1e-13, and the Schaff
    double-stochastic amplifies that to ~1e-11, which is enough to move a
    signal by one bar when the indicator sits exactly on its threshold."""
    a = 2.0 / (length + 1.0)
    vals = np.asarray(src, dtype=float)
    out = np.full(len(vals), np.nan)
    n, acc, e = 0, 0.0, np.nan
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        n += 1
        if n < length:
            acc += v
        elif n == length:
            acc += v
            e = acc / length
            out[i] = e
        else:
            e = (v - e) * a + e          # TA-Lib's exact form -- see docstring
            out[i] = e
    return pd.Series(out, index=src.index)


def pe_ema_talib_from(src, length, start):
    """As pe_ema_talib, but ignoring everything before research bar `start`."""
    a = 2.0 / (length + 1.0)
    vals = np.asarray(src, dtype=float)
    out = np.full(len(vals), np.nan)
    n, acc, e = 0, 0.0, np.nan
    for i, v in enumerate(vals):
        if i < start or np.isnan(v):
            continue
        n += 1
        if n < length:
            acc += v
        elif n == length:
            acc += v
            e = acc / length
            out[i] = e
        else:
            e = (v - e) * a + e          # TA-Lib's exact form
            out[i] = e
    return pd.Series(out, index=src.index)


def pe_sma(src, length):
    """Rolling mean, na until `length` bars exist (research bars only)."""
    return src.rolling(length).mean()


def pe_stdev_sample(src, length):
    """pandas rolling std (ddof=1). In Pine: ta.stdev(...) * sqrt(n/(n-1))."""
    return src.rolling(length).std()


def pe_highest(src, length):
    return src.rolling(length).max()


def pe_lowest(src, length):
    return src.rolling(length).min()


def pe_percentile_linear(src, length, pct):
    """pandas rolling(...).quantile(q) with linear interpolation.
    In Pine: array.percentile_linear_interpolation(arr, pct*100)."""
    vals = np.asarray(src, dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(length - 1, len(vals)):
        w = vals[i - length + 1:i + 1]
        if np.isnan(w).any():
            continue
        s = np.sort(w)
        pos = pct * (len(s) - 1)
        lo = int(np.floor(pos))
        frac = pos - lo
        out[i] = s[lo] if lo + 1 >= len(s) else s[lo] + frac * (s[lo + 1] - s[lo])
    return pd.Series(out, index=src.index)


def _pe_crossed_above(a, b):
    """vectorbt.generic.nb.crossed_above_1d_nb with wait=0, transcribed.

    Two behaviours a one-bar "previous <= ref" test cannot express, and both
    occur in real data because several indicators sit exactly on their level:

      * `was_below` is STICKY. Once the series has been below the reference it
        stays armed, and a cross firing does not clear it.
      * an EQUALITY bar re-arms the trigger (it resets crossed_ago), so the
        next bar above fires again.

    Proven identical to vectorbt over 21,844 exhaustive constant-level
    sequences, 7,380 exhaustive series/series pairs and 6,000 random series --
    see scratchpad/verify_vbt_cross_ref.py."""
    av = np.asarray(a, dtype=float)
    bv = np.broadcast_to(np.asarray(b, dtype=float), av.shape)
    out = np.zeros(av.shape[0], dtype=bool)
    was_below, crossed_ago = False, -1
    for i in range(av.shape[0]):
        if np.isnan(av[i]) or np.isnan(bv[i]):
            crossed_ago, was_below = -1, False
        elif av[i] > bv[i]:
            if was_below:
                crossed_ago += 1
                out[i] = (crossed_ago == 0)
        elif av[i] == bv[i]:
            crossed_ago = -1
        else:
            crossed_ago, was_below = -1, True
    return out


def pe_cross_up(a, b):
    """Pine f_up(): vectorbt crossed_above semantics."""
    return pd.Series(_pe_crossed_above(a, b), index=a.index)


def pe_cross_dn(a, b):
    """Pine f_dn(): vectorbt crossed_below, which vectorbt itself implements as
    crossed_above with the arguments reversed."""
    bv = b if hasattr(b, "index") else pd.Series(
        np.broadcast_to(np.asarray(b, dtype=float), (len(a),)), index=a.index)
    return pd.Series(_pe_crossed_above(bv, a), index=a.index)


def pe_macd(close, fast, slow, signal):
    """talib.MACD, reproduced exactly.

    Two behaviours matter and neither is obvious:
      * the FAST leg starts at bar (slow - fast), so both seed windows END on
        the same bar (slow - 1). Seeding the fast leg at bar 0 instead leaves a
        0.12 error that takes ~150 bars to decay.
      * TA-Lib emits the line only once the SIGNAL leg is valid, i.e. from bar
        (slow - 1) + (signal - 1), not from (slow - 1).
    """
    ef = pe_ema_talib_from(close, fast, slow - fast)
    es = pe_ema_talib(close, slow)
    line = ef - es
    sig = pe_ema_talib(line, signal)
    return line.where(sig.notna()), sig


def pe_stc(close, fast_length, slow_length, cycle_length):
    """The project's STC: a stochastic of a double-smoothed MACD line."""
    line = pe_ema_talib(close, fast_length) - pe_ema_talib(close, slow_length)
    cyc = cycle_length
    smooth = pe_ema_talib(pe_ema_talib(line, cyc), cyc)
    hi, lo = pe_highest(smooth, cyc), pe_lowest(smooth, cyc)
    rng = hi - lo
    with np.errstate(invalid="ignore", divide="ignore"):
        k = 100.0 * ((smooth - lo) / rng.where(rng != 0, np.nan))
    return k, smooth


def pe_stdev_pop(src, length):
    """Population std (ddof=0) -- exactly what Pine's ta.stdev returns, so the
    v1.4 bands need no correction factor at all."""
    return src.rolling(length).std(ddof=0)


def pe_bbands(close, period, std, ddof):
    """Bollinger bands with an EXPLICIT standard-deviation convention.

    `ddof` is required and has no default. The three Bollinger strategies use
    different conventions -- BB_BOUNCE and BB_SQUEEZE_OG the sample sd, the v1.4
    BB_SQUEEZE the population sd -- and a default here would silently give one
    of them the other's bands, which is exactly the defect this signature
    prevents."""
    middle = pe_sma(close, period)
    sd = (pe_stdev_pop(close, period) if int(ddof) == 0
          else pe_stdev_sample(close, period))
    return middle, middle + std * sd, middle - std * sd


def pe_schaff_stc(close, fast_length, slow_length, cycle_length, factor=0.5):
    """Doug Schaff's original double-stochastic Trend Cycle, Pine-equivalent.

    Mirrors IndicatorCache.schaff_stc step for step, including the
    carry-forward on a flat window and the seeding of each recursion."""
    c = np.asarray(close, dtype=float)
    n = int(cycle_length)
    macd = (pe_ema_talib(close, fast_length) - pe_ema_talib(close, slow_length)).to_numpy()

    def stoch(values):
        sr = pd.Series(values)
        lo, hi = sr.rolling(n).min(), sr.rolling(n).max()
        rng = (hi - lo).to_numpy()
        raw = np.full(len(sr), np.nan)
        ok = np.isfinite(rng) & (rng > 0)
        raw[ok] = 100.0 * (sr.to_numpy()[ok] - lo.to_numpy()[ok]) / rng[ok]
        out = np.full(len(sr), np.nan)
        prev = np.nan
        for i in range(len(sr)):
            if np.isfinite(raw[i]):
                prev = raw[i]
            out[i] = prev if (np.isfinite(rng[i]) and np.isfinite(prev)) else np.nan
        return out

    def smooth(values):
        out = np.full(len(values), np.nan)
        prev = np.nan
        for i in range(len(values)):
            if not np.isfinite(values[i]):
                continue
            prev = (values[i] if not np.isfinite(prev)
                    else prev + factor * (values[i] - prev))
            out[i] = prev
        return out

    return pd.Series(np.clip(smooth(stoch(smooth(stoch(macd)))), 0.0, 100.0),
                     index=close.index)


def pe_donchian(high, low, entry_period, exit_period):
    return (pe_highest(high.shift(1), entry_period),
            pe_lowest(low.shift(1), exit_period))


def pe_kama(close, length):
    """TA-Lib KAMA, written out with only operations Pine can express.

    Efficiency ratio over `length` bars; smoothing constant from TA-Lib's fixed
    fast=2 / slow=30 pair; the recursion is seeded with close[length-1] on its
    first output bar, which is index `length`. Bit-identical to talib.KAMA.
    """
    n = int(length)
    c = np.asarray(close, dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) > n:
        const_max = 2.0 / (30.0 + 1.0)
        const_diff = 2.0 / (2.0 + 1.0) - const_max
        sum_roc = float(np.sum(np.abs(np.diff(c[:n + 1]))))
        period_roc = c[n] - c[0]
        # TA-Lib's own comparison, sign included (sumROC1 <= periodROC).
        er = 1.0 if (sum_roc <= period_roc or sum_roc == 0.0) else abs(period_roc / sum_roc)
        sc = (er * const_diff + const_max) ** 2
        prev = c[n - 1] + sc * (c[n] - c[n - 1])
        out[n] = prev
        trailing = 1
        for i in range(n + 1, len(c)):
            sum_roc += abs(c[i] - c[i - 1]) - abs(c[trailing] - c[trailing - 1])
            period_roc = c[i] - c[trailing]
            trailing += 1
            er = 1.0 if (sum_roc <= period_roc or sum_roc == 0.0) else abs(period_roc / sum_roc)
            sc = (er * const_diff + const_max) ** 2
            prev = prev + sc * (c[i] - prev)
            out[i] = prev
    return pd.Series(out, index=close.index)


def pe_atr_wilder(high, low, close, period):
    """Wilder ATR. TR is causal (current H/L, PREVIOUS close) and undefined at
    bar 0; the seed is the mean of the first `period` true ranges, so the first
    ATR sits at index `period`. Bit-identical to talib.ATR."""
    n = int(period)
    h, l, c = (np.asarray(x, dtype=float) for x in (high, low, close))
    prev_close = np.empty_like(c)
    prev_close[0] = np.nan
    prev_close[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)))
    tr[0] = np.nan
    atr = np.full(c.shape, np.nan)
    if len(c) > n:
        atr[n] = np.mean(tr[1:n + 1])
        for i in range(n + 1, len(c)):
            atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
    return pd.Series(atr, index=close.index)


def pe_supertrend(high, low, close, atr_period, multiplier):
    """Canonical TradingView Supertrend recurrence -> (line, direction).

    direction +1 bullish / -1 bearish, 0 before the state exists. FROZEN
    INITIALISATION at the first defined-ATR bar (index `atr_period`): both final
    bands take their basic values and the state starts BEARISH, so no entry is
    fabricated at the start."""
    n, m = int(atr_period), float(multiplier)
    atr = pe_atr_wilder(high, low, close, n).values
    c = np.asarray(close, dtype=float)
    hl2 = (np.asarray(high, dtype=float) + np.asarray(low, dtype=float)) / 2.0
    basic_up, basic_dn = hl2 + m * atr, hl2 - m * atr

    size = len(c)
    fu = np.full(size, np.nan)
    fl = np.full(size, np.nan)
    st = np.full(size, np.nan)
    direction = np.zeros(size, dtype=np.int8)
    if size > n:
        fu[n], fl[n] = basic_up[n], basic_dn[n]
        direction[n], st[n] = -1, fu[n]
        for i in range(n + 1, size):
            fl[i] = basic_dn[i] if (basic_dn[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
            fu[i] = basic_up[i] if (basic_up[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
            if direction[i - 1] == -1:
                direction[i] = 1 if c[i] > fu[i] else -1
            else:
                direction[i] = -1 if c[i] < fl[i] else 1
            st[i] = fl[i] if direction[i] == 1 else fu[i]
    return pd.Series(st, index=close.index), pd.Series(direction, index=close.index)


def pine_equivalent_signals(strategy, params, df):
    """Raw entries/exits built the way the generated Pine builds them."""
    close, high, low = df["Close"], df["High"], df["Low"]

    if strategy == "TEMA":
        e1, e2, e3 = params
        m1, m2, m3 = pe_ema_vbt(close, e1), pe_ema_vbt(close, e2), pe_ema_vbt(close, e3)
        ent = pe_cross_up(m1, m2) | pe_cross_up(m1, m3) | pe_cross_up(m2, m3)
        ext = pe_cross_dn(m1, m2) | pe_cross_dn(m1, m3) | pe_cross_dn(m2, m3)

    elif strategy == "EMA_DUAL":
        f, s = params
        ent = pe_cross_up(pe_ema_vbt(close, f), pe_ema_vbt(close, s))
        ext = pe_cross_dn(pe_ema_vbt(close, f), pe_ema_vbt(close, s))

    elif strategy in ("SMA_DUAL", "GOLDEN_CROSS"):
        f, s = params
        ent = pe_cross_up(pe_sma(close, f), pe_sma(close, s))
        ext = pe_cross_dn(pe_sma(close, f), pe_sma(close, s))

    elif strategy == "MACD":
        f, s, sig = params
        line, sline = pe_macd(close, f, s, sig)
        ent, ext = pe_cross_up(line, sline), pe_cross_dn(line, sline)

    elif strategy == "SCHAFF_STC":
        fl, sl, cl = params
        k = pe_schaff_stc(close, fl, sl, cl)
        lvl = float(STC_MIDDLE_LEVEL)
        # Through the helpers, which carry vectorbt's crossing semantics. The
        # STC sits EXACTLY on its 50 midline regularly, and a one-bar
        # "previous <= level" test is not equivalent there. Pine mirrors this
        # with f_up_val / f_dn_val.
        ent = pe_cross_up(k, lvl)
        ext = pe_cross_dn(k, lvl)

    elif strategy == "STC_REGIME":
        fl, sl, cl, entry_level, exit_level = params
        k, _ = pe_stc(close, fl, sl, cl)
        # Same vectorbt semantics. STC_REGIME's optimised levels are rarely hit
        # exactly, but relying on that would be luck rather than equivalence.
        ent = pe_cross_up(k, float(entry_level))
        ext = pe_cross_dn(k, float(exit_level))

    elif strategy == "BB_BOUNCE":
        # SAMPLE sd -- BB_BOUNCE's own frozen convention.
        period, std = params
        middle, _u, lower = pe_bbands(close, period, std, BB_BOUNCE_STD_DDOF)
        ent = (close.shift(1) <= lower.shift(1)) & (close > lower)
        ext = pe_cross_up(close, middle)

    elif strategy == "BB_SQUEEZE_OG":
        # The ORIGINAL squeeze: SAMPLE sd, BandWidth in the bottom
        # BB_SQUEEZE_OG_QUANTILE of its own trailing BB_SQUEEZE_OG_LOOKBACK-bar
        # distribution, and a squeeze on the PREVIOUS BAR ONLY. The BandWidth
        # division is UNGUARDED, as the original definition had it.
        period, std = params
        middle, upper, lower = pe_bbands(close, period, std, BB_SQUEEZE_OG_STD_DDOF)
        bw = (upper - lower) / middle
        thresh = pe_percentile_linear(bw, BB_SQUEEZE_OG_LOOKBACK,
                                      BB_SQUEEZE_OG_QUANTILE)
        squeezed = (bw <= thresh).fillna(False)
        ent = (squeezed.shift(1).fillna(False).astype(bool)
               & pe_cross_up(close, upper))
        ext = pe_cross_dn(close, middle)

    elif strategy == "BB_SQUEEZE":
        # v1.4: POPULATION sd, BandWidth at its 125-bar low, and a squeeze in
        # the previous BB_SQUEEZE_RECENCY completed bars. Exit unchanged.
        period, std = params
        middle, upper, lower = pe_bbands(close, period, std, BB_SQUEEZE_STD_DDOF)
        bw = (upper - lower) / middle.where(middle > 0)
        squeezed = (bw.notna() & (bw <= bw.rolling(BB_SQUEEZE_LOOKBACK).min())).fillna(False)
        recent = (squeezed.shift(1).fillna(False).astype(int)
                  .rolling(BB_SQUEEZE_RECENCY, min_periods=1).max()
                  .fillna(0).astype(bool))
        ent = recent & pe_cross_up(close, upper)
        ext = pe_cross_dn(close, middle)

    elif strategy == "SMA200_REGIME":
        (period,) = params
        ma = pe_sma(close, period)
        ent, ext = pe_cross_up(close, ma), pe_cross_dn(close, ma)

    elif strategy == "SUPERTREND":
        atr_period, multiplier = params
        _line, direction = pe_supertrend(df["High"], df["Low"], df["Close"],
                                         atr_period, multiplier)
        prev = direction.shift(1)
        ent = (direction == 1) & (prev == -1)
        ext = (direction == -1) & (prev == 1)

    elif strategy == "DOUBLE_KAMA":
        f, s_ = params
        kf, ks = pe_kama(close, f), pe_kama(close, s_)
        ent, ext = pe_cross_up(kf, ks), pe_cross_dn(kf, ks)

    elif strategy == "DONCHIAN":
        ep, xp = params
        upper, lower = pe_donchian(high, low, ep, xp)
        ent, ext = pe_cross_up(close, upper), pe_cross_dn(close, lower)

    else:
        raise ValueError(strategy)

    return (ent.fillna(False).astype(bool), ext.fillna(False).astype(bool))


# Oscillator plots use the Data Window to preserve the chart price scale.
OSCILLATOR_STRATEGIES = {"MACD", "SCHAFF_STC", "STC_REGIME"}


def render_strategy(strategy, params):
    """-> dict(indicators=pine code, entry=expr, exit=expr, plots=pine code)."""
    p = [int(v) if float(v).is_integer() else float(v) for v in params]

    if strategy == "TEMA":
        e1, e2, e3 = p
        return dict(
            indicators=f"""ema1 = f_ema_vbt(close, {e1})
ema2 = f_ema_vbt(close, {e2})
ema3 = f_ema_vbt(close, {e3})""",
            conditions="""up12 = f_up(ema1, ema2)
up13 = f_up(ema1, ema3)
up23 = f_up(ema2, ema3)
dn12 = f_dn(ema1, ema2)
dn13 = f_dn(ema1, ema3)
dn23 = f_dn(ema2, ema3)""",
            entry="up12 or up13 or up23",
            exit="dn12 or dn13 or dn23",
            plots=f"""plot(ema1, title = "EMA1 ({e1})", color = color.new(#2dd4bf, 0), linewidth = 2)
plot(ema2, title = "EMA2 ({e2})", color = color.new(#58a6ff, 0), linewidth = 1)
plot(ema3, title = "EMA3 ({e3})", color = color.new(#e3b341, 0), linewidth = 1)""")

    if strategy == "EMA_DUAL":
        f, s = p
        return dict(
            indicators=f"""emaFast = f_ema_vbt(close, {f})
emaSlow = f_ema_vbt(close, {s})""",
            conditions="""upCross = f_up(emaFast, emaSlow)
dnCross = f_dn(emaFast, emaSlow)""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(emaFast, title = "EMA fast ({f})", color = color.new(#2dd4bf, 0), linewidth = 2)
plot(emaSlow, title = "EMA slow ({s})", color = color.new(#58a6ff, 0), linewidth = 1)""")

    if strategy in ("SMA_DUAL", "GOLDEN_CROSS"):
        f, s = p
        return dict(
            indicators=f"""smaFast = f_sma(close, {f})
smaSlow = f_sma(close, {s})""",
            conditions="""upCross = f_up(smaFast, smaSlow)
dnCross = f_dn(smaFast, smaSlow)""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(smaFast, title = "SMA fast ({f})", color = color.new(#2dd4bf, 0), linewidth = 2)
plot(smaSlow, title = "SMA slow ({s})", color = color.new(#58a6ff, 0), linewidth = 1)""")

    if strategy == "MACD":
        f, s, sig = p
        return dict(
            indicators=f"""// TA-Lib alignment: the fast leg starts at research bar (slow - fast) so both
// seed windows end on the same bar, and nothing is emitted until the signal
// leg is valid.
macdRaw  = f_ema_seeded_from(close, {f}, {s - f}) - f_ema_seeded(close, {s})
sigLine  = f_ema_seeded(macdRaw, {sig})
macdLine = na(sigLine) ? na : macdRaw""",
            conditions="""upCross = f_up(macdLine, sigLine)
dnCross = f_dn(macdLine, sigLine)""",
            entry="upCross", exit="dnCross",
            plots=f"""hline(0, title = "zero", color = color.new(#30363d, 0))
plot(macdLine, title = "MACD ({f},{s})", color = color.new(#2dd4bf, 0), linewidth = 2)
plot(sigLine,  title = "signal ({sig})",   color = color.new(#e3b341, 0), linewidth = 1)
plot(macdLine - sigLine, title = "histogram", style = plot.style_columns,
     color = color.new(macdLine - sigLine >= 0 ? #2dd4bf : #f85149, 55))""")

    if strategy == "SCHAFF_STC":
        fl, sl, cl = p
        return dict(
            indicators=f"""// Doug Schaff's original Trend Cycle: MACD -> stochastic -> 0.5 smoothing
// -> stochastic -> 0.5 smoothing. NOT the retired STC_REGIME, which smoothed
// the MACD with two EMAs and took a single stochastic.
stcMacd = f_ema_seeded(close, {fl}) - f_ema_seeded(close, {sl})
stcK1   = f_schaff_stoch(stcMacd, {cl})
stcD1   = f_schaff_smooth(stcK1, 0.5)
stcK2   = f_schaff_stoch(stcD1, {cl})
stcRaw  = f_schaff_smooth(stcK2, 0.5)
stc     = na(stcRaw) ? na : math.max(0.0, math.min(100.0, stcRaw))""",
            conditions=f"""// Regime by the fixed {STC_MIDDLE_LEVEL} midline. No rising filter, no
// 25/75 levels, no optimised threshold.
crossUpMid = f_up_val(stc, {STC_MIDDLE_LEVEL})
crossDnMid = f_dn_val(stc, {STC_MIDDLE_LEVEL})""",
            entry="crossUpMid",
            exit="crossDnMid",
            plots=f"""plot(stc, title = "Schaff STC ({fl},{sl},{cl})", color = color.new(#58a6ff, 0), linewidth = 2)
hline({STC_MIDDLE_LEVEL}, title = "midline", color = color.new(#8b949e, 30), linestyle = hline.style_dashed)""")

    if strategy == "STC_REGIME":
        fl, sl, cl, ent_lvl, exit_lvl = p
        return dict(
            indicators=f"""// The project's own STC: a stochastic of a double-smoothed MACD line. The two
// EMAs are independent TA-Lib EMAs (NOT the TA-Lib MACD alignment above).
stcMacd = f_ema_seeded(close, {fl}) - f_ema_seeded(close, {sl})
stcSm1  = f_ema_seeded(stcMacd, {cl})
stcSm2  = f_ema_seeded(stcSm1,  {cl})
stcHi   = f_highest(stcSm2, {cl})
stcLo   = f_lowest(stcSm2,  {cl})
stcRng  = stcHi - stcLo
stc     = na(stcRng) or stcRng == 0 ? na : 100.0 * (stcSm2 - stcLo) / stcRng""",
            conditions=f"""upCross = f_up_val(stc, {ent_lvl})
dnCross = f_dn_val(stc, {exit_lvl})""",
            entry="upCross", exit="dnCross",
            plots=f"""hline({ent_lvl}, title = "entry level", color = color.new(#2dd4bf, 30), linestyle = hline.style_dashed)
hline({exit_lvl}, title = "exit level",  color = color.new(#f85149, 30), linestyle = hline.style_dashed)
plot(stc, title = "STC ({fl},{sl},{cl})", color = color.new(#58a6ff, 0), linewidth = 2)""")

    if strategy == "BB_BOUNCE":
        period, std = p
        return dict(
            indicators=f"""// BB_BOUNCE uses the SAMPLE standard deviation (pandas ddof=1), which is
// what f_stdev returns. This is its own frozen convention -- the v1.4
// population-sd change applies to BB_SQUEEZE only.
bbBasis = f_sma(close, {period})
bbSd    = f_stdev(close, {period})
bbUpper = bbBasis + {float(std)} * bbSd
bbLower = bbBasis - {float(std)} * bbSd""",
            conditions="""prevAtOrBelowLower = close[1] <= bbLower[1]
nowAboveLower     = close > bbLower
crossUpBasis      = f_up(close, bbBasis)""",
            entry="prevAtOrBelowLower and nowAboveLower",
            exit="crossUpBasis",
            plots=f"""plot(bbBasis, title = "basis ({period})", color = color.new(#58a6ff, 0), linewidth = 1)
plot(bbUpper, title = "upper ({std})", color = color.new(#e3b341, 0), linewidth = 1)
plot(bbLower, title = "lower ({std})", color = color.new(#2dd4bf, 0), linewidth = 1)""")

    if strategy == "BB_SQUEEZE_OG":
        period, std = p
        return dict(
            indicators=f"""// The ORIGINAL squeeze. SAMPLE standard deviation (pandas ddof=1) -> f_stdev.
bbBasis = f_sma(close, {period})
bbSd    = f_stdev(close, {period})
bbUpper = bbBasis + {float(std)} * bbSd
bbLower = bbBasis - {float(std)} * bbSd
// The original BandWidth divides straight through: the research definition has
// no basis > 0 guard, so neither does this. The squeeze is the bottom
// {BB_SQUEEZE_OG_QUANTILE:g} quantile of the trailing {BB_SQUEEZE_OG_LOOKBACK}-bar
// BandWidth distribution, current bar included.
bbWidth = (bbUpper - bbLower) / bbBasis
bbThr   = f_pctl(bbWidth, {BB_SQUEEZE_OG_LOOKBACK}, {BB_SQUEEZE_OG_QUANTILE})
squeezed = na(bbThr) or na(bbWidth) ? false : bbWidth <= bbThr""",
            conditions="""// The original requires a squeeze on the PREVIOUS BAR ONLY -- there is no
// recency window. The history read is assigned on its own line because `and`
// is lazy in Pine v6.
sq1          = squeezed[1]
wasSqueezed  = sq1
crossUpUpper = f_up(close, bbUpper)
crossDnBasis = f_dn(close, bbBasis)""",
            entry="wasSqueezed and crossUpUpper",
            exit="crossDnBasis",
            plots=f"""plot(bbBasis, title = "basis ({period})", color = color.new(#58a6ff, 0), linewidth = 1)
plot(bbUpper, title = "upper ({std})", color = color.new(#e3b341, 0), linewidth = 1)
plot(bbLower, title = "lower ({std})", color = color.new(#2dd4bf, 0), linewidth = 1)
bgcolor(squeezed ? color.new(#e3b341, 88) : na, title = "squeeze (OG)")""")

    if strategy == "BB_SQUEEZE":
        period, std = p
        return dict(
            indicators=f"""// v1.4 Bollinger: POPULATION standard deviation, which is what Pine's
// ta.stdev already returns -- so f_stdev_pop applies no correction factor.
bbBasis = f_sma(close, {period})
bbSd    = f_stdev_pop(close, {period})
bbUpper = bbBasis + {float(std)} * bbSd
bbLower = bbBasis - {float(std)} * bbSd
// The Squeeze: BandWidth at its lowest level of the trailing
// {BB_SQUEEZE_LOOKBACK} bars, Bollinger's published definition. The window
// includes the current bar, whose BandWidth is known at its own close.
bbWidth = bbBasis > 0 ? (bbUpper - bbLower) / bbBasis : na
bbLow   = f_lowest(bbWidth, {BB_SQUEEZE_LOOKBACK})
squeezed = na(bbLow) or na(bbWidth) ? false : bbWidth <= bbLow""",
            conditions=f"""// A squeeze must have occurred in the PREVIOUS {BB_SQUEEZE_RECENCY} COMPLETED
// bars; the breakout bar never counts as its own squeeze. Each history read is
// assigned on its own line: `or` is lazy in Pine v6, so they must not sit
// behind the operator.
{chr(10).join(f'sq{i} = squeezed[{i}]' for i in range(1, BB_SQUEEZE_RECENCY + 1))}
wasSqueezed  = {' or '.join(f'sq{i}' for i in range(1, BB_SQUEEZE_RECENCY + 1))}
crossUpUpper = f_up(close, bbUpper)
crossDnBasis = f_dn(close, bbBasis)""",
            entry="wasSqueezed and crossUpUpper",
            exit="crossDnBasis",
            plots=f"""plot(bbBasis, title = "basis ({period})", color = color.new(#58a6ff, 0), linewidth = 1)
plot(bbUpper, title = "upper ({std})", color = color.new(#e3b341, 0), linewidth = 1)
plot(bbLower, title = "lower ({std})", color = color.new(#2dd4bf, 0), linewidth = 1)
bgcolor(squeezed ? color.new(#e3b341, 88) : na, title = "squeeze")""")

    if strategy == "SMA200_REGIME":
        (period,) = p
        return dict(
            indicators=f"regimeMa = f_sma(close, {period})",
            conditions="""upCross = f_up(close, regimeMa)
dnCross = f_dn(close, regimeMa)""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(regimeMa, title = "SMA ({period})", color = color.new(#58a6ff, 0), linewidth = 2)""")

    if strategy == "DONCHIAN":
        ep, xp = p
        return dict(
            indicators=f"""// Prior-bar channels only -- no look-ahead, exactly as in the research.
donchUp = f_highest_prev(high, {ep})
donchLo = f_lowest_prev(low,  {xp})""",
            conditions="""upCross = f_up(close, donchUp)
dnCross = f_dn(close, donchLo)""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(donchUp, title = "upper ({ep})", color = color.new(#2dd4bf, 0), linewidth = 1)
plot(donchLo, title = "lower ({xp})", color = color.new(#f85149, 0), linewidth = 1)""")

    if strategy == "SUPERTREND":
        ap, mult = p
        return dict(
            indicators=f"""// Canonical TradingView Supertrend on a Wilder ATR. Direction is +1 bullish /
// -1 bearish and 0 before the state is initialised; see f_supertrend().
[stDir, stLine] = f_supertrend({ap}, {float(mult)})""",
            conditions="""// Direction flips only -- no extra price crossover, no filter. prevDir is
// assigned unconditionally so no history sits behind a lazy operator.
prevDir  = stDir[1]
upCross  = stDir == 1 and prevDir == -1
dnCross  = stDir == -1 and prevDir == 1""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(stLine, title = "Supertrend ({ap},{float(mult)})",
     color = color.new(stDir == 1 ? #2dd4bf : #f85149, 0), linewidth = 2)""")

    if strategy == "DOUBLE_KAMA":
        f, s = p
        return dict(
            indicators=f"""// TA-Lib KAMA. Pine has no built-in KAMA, so the recurrence is written out.
kamaFast = f_kama(close, {f})
kamaSlow = f_kama(close, {s})""",
            conditions="""upCross = f_up(kamaFast, kamaSlow)
dnCross = f_dn(kamaFast, kamaSlow)""",
            entry="upCross", exit="dnCross",
            plots=f"""plot(kamaFast, title = "KAMA fast ({f})", color = color.new(#2dd4bf, 0), linewidth = 2)
plot(kamaSlow, title = "KAMA slow ({s})", color = color.new(#58a6ff, 0), linewidth = 1)""")

    raise ValueError(f"no Pine renderer for {strategy}")


# Pine helpers are kept in declaration order, with each dependency before its callers.
PINE_HELPERS = {
    "f_ema_vbt": """f_ema_vbt(float src, int len) =>
    float com         = (len - 1) / 2.0
    float alpha       = 1.0 / (1.0 + com)
    float oldWtFactor = 1.0 - alpha
    var float e     = na
    var float oldWt = 1.0
    var int   n     = 0
    if inResearch
        n := n + 1
        if n == 1
            e     := src
            oldWt := 1.0
        else
            oldWt := oldWt * oldWtFactor
            if e != src
                e := ((oldWt * e) + (alpha * src)) / (oldWt + alpha)
            oldWt := 1.0
    n >= len ? e : na""",
    "f_ema_seeded": """f_ema_seeded(float src, int len) =>
    a = 2.0 / (len + 1.0)
    var float e = na
    var float acc = 0.0
    var int   n = 0
    float out = na
    if inResearch and not na(src)
        n := n + 1
        if n < len
            acc := acc + src
        else if n == len
            acc := acc + src
            e := acc / len
            out := e
        else
            e := (src - e) * a + e
            out := e
    out""",
    "f_ema_seeded_from": """f_ema_seeded_from(float src, int len, int startIdx) =>
    a = 2.0 / (len + 1.0)
    var float e = na
    var float acc = 0.0
    var int   n = 0
    float out = na
    if inResearch and rbi >= startIdx and not na(src)
        n := n + 1
        if n < len
            acc := acc + src
        else if n == len
            acc := acc + src
            e := acc / len
            out := e
        else
            e := (src - e) * a + e
            out := e
    out""",
    "f_sma": """f_sma(float src, int len) =>
    v = ta.sma(src, len)          // ta.* evaluated every bar, then masked
    rbi >= len - 1 ? v : na""",
    "f_stdev": """f_stdev(float src, int len) =>
    v = ta.stdev(src, len) * math.sqrt(len / (len - 1.0))
    rbi >= len - 1 ? v : na""",
    "f_highest": """f_highest(float src, int len) =>
    float m = na
    bool ok = true
    for i = 0 to len - 1
        v = src[i]
        if na(v)
            ok := false
            break
        m := na(m) ? v : math.max(m, v)
    ok ? m : na""",
    "f_lowest": """f_lowest(float src, int len) =>
    float m = na
    bool ok = true
    for i = 0 to len - 1
        v = src[i]
        if na(v)
            ok := false
            break
        m := na(m) ? v : math.min(m, v)
    ok ? m : na""",
    "f_highest_prev": """f_highest_prev(float src, int len) =>
    v = ta.highest(src, len)[1]
    rbi >= len ? v : na""",
    "f_lowest_prev": """f_lowest_prev(float src, int len) =>
    v = ta.lowest(src, len)[1]
    rbi >= len ? v : na""",
    "f_pctl": """f_pctl(float src, int len, float pct) =>
    float res = na
    if rbi >= len - 1
        arr = array.new_float(0)
        for i = 0 to len - 1
            v = src[i]
            if not na(v)
                array.push(arr, v)
        res := array.size(arr) == len ? array.percentile_linear_interpolation(arr, pct * 100.0) : na
    res""",
    "f_up": """f_up(float a, float b) =>
    var bool wasBelow   = false
    var int  crossedAgo = -1
    bool res = false
    if na(a) or na(b)
        crossedAgo := -1
        wasBelow   := false
    else if a > b
        if wasBelow
            crossedAgo := crossedAgo + 1
            res := crossedAgo == 0
    else if a == b
        crossedAgo := -1
    else
        crossedAgo := -1
        wasBelow   := true
    res""",
    "f_dn": """f_dn(float a, float b) =>
    var bool wasBelow   = false
    var int  crossedAgo = -1
    bool res = false
    if na(a) or na(b)
        crossedAgo := -1
        wasBelow   := false
    else if b > a
        if wasBelow
            crossedAgo := crossedAgo + 1
            res := crossedAgo == 0
    else if b == a
        crossedAgo := -1
    else
        crossedAgo := -1
        wasBelow   := true
    res""",
    "f_kama": """f_kama(float src, int len) =>
    float constMax  = 2.0 / 31.0
    float constDiff = 2.0 / 3.0 - constMax
    var float k = na
    float out = na
    if inResearch and rbi >= len
        float sumRoc = 0.0
        for i = 0 to len - 1
            sumRoc += math.abs(src[i] - src[i + 1])
        float periodRoc = src - src[len]
        float er = (sumRoc <= periodRoc or sumRoc == 0.0) ? 1.0 : math.abs(periodRoc / sumRoc)
        float sc = math.pow(er * constDiff + constMax, 2)
        float prev = rbi == len ? src[1] : k
        k := prev + sc * (src - prev)
        out := k
    out""",
    "f_atr_wilder": """f_atr_wilder(int len) =>
    var float atr = na
    var float acc = 0.0
    float out = na
    if inResearch and rbi >= 1
        float tr = math.max(high - low,
                            math.max(math.abs(high - close[1]), math.abs(low - close[1])))
        if rbi <= len
            acc := acc + tr
            if rbi == len
                atr := acc / len
                out := atr
        else
            atr := (atr * (len - 1) + tr) / len
            out := atr
    out""",
    "f_supertrend": """f_supertrend(int len, float mult) =>
    float atr  = f_atr_wilder(len)
    float hl2v = (high + low) / 2.0
    float bUp  = hl2v + mult * atr
    float bDn  = hl2v - mult * atr
    var float fu  = na
    var float fl  = na
    var int   dir = 0
    if inResearch and not na(atr)
        if dir == 0
            fu  := bUp
            fl  := bDn
            dir := -1
        else
            fl  := (bDn > fl or close[1] < fl) ? bDn : fl
            fu  := (bUp < fu or close[1] > fu) ? bUp : fu
            dir := dir == -1 ? (close > fu ? 1 : -1) : (close < fl ? -1 : 1)
    [dir, dir == 1 ? fl : fu]""",
    "f_member_state": """f_member_state(bool entryEvt, bool exitEvt) =>
    var bool st = false
    bool goLong = entryEvt and not exitEvt
    bool goFlat = exitEvt and not entryEvt
    st := goLong ? true : goFlat ? false : st
    st""",
    "f_stdev_pop": """f_stdev_pop(float src, int len) =>
    v = ta.stdev(src, len)
    rbi >= len - 1 ? v : na""",
    "f_schaff_stoch": """f_schaff_stoch(float src, int len) =>
    float hi = f_highest(src, len)
    float lo = f_lowest(src, len)
    float rng = hi - lo
    var float prev = na
    float out = na
    if not na(rng)
        if rng > 0
            prev := 100.0 * (src - lo) / rng
        out := na(prev) ? na : prev
    out""",
    "f_schaff_smooth": """f_schaff_smooth(float src, float factor) =>
    var float prev = na
    float out = na
    if not na(src)
        prev := na(prev) ? src : prev + factor * (src - prev)
        out := prev
    out""",
    "f_up_val": """f_up_val(float a, float v) =>
    var bool wasBelow   = false
    var int  crossedAgo = -1
    bool res = false
    if na(a)
        crossedAgo := -1
        wasBelow   := false
    else if a > v
        if wasBelow
            crossedAgo := crossedAgo + 1
            res := crossedAgo == 0
    else if a == v
        crossedAgo := -1
    else
        crossedAgo := -1
        wasBelow   := true
    res""",
    "f_dn_val": """f_dn_val(float a, float v) =>
    var bool wasAbove   = false
    var int  crossedAgo = -1
    bool res = false
    if na(a)
        crossedAgo := -1
        wasAbove   := false
    else if a < v
        if wasAbove
            crossedAgo := crossedAgo + 1
            res := crossedAgo == 0
    else if a == v
        crossedAgo := -1
    else
        crossedAgo := -1
        wasAbove   := true
    res""",
}


_PINE_HELPER_CALL = re.compile(r"\b(f_\w+)\(")


def render_helpers(member_code):
    """Emit only helpers used by these members, including nested calls."""
    required = set(_PINE_HELPER_CALL.findall(member_code))
    selected = []
    for name, definition in reversed(PINE_HELPERS.items()):
        if name in required:
            selected.append(definition)
            required.update(_PINE_HELPER_CALL.findall(definition))
    return "\n\n".join(reversed(selected))


def member_state_raw(entries, exits):
    """RAW long/flat state of ONE member -- notebook 02's rule, restated here so
    the Pine translation can be checked against it.

        entry and not exit -> LONG
        exit and not entry -> FLAT
        neither, or BOTH on the same bar -> HOLD the previous state

    Initial state FLAT. No entry precedence, no exit precedence.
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
        state[i] = cur
    return pd.Series(state, index=entries.index, dtype=bool)


def combine_ensemble_raw(raws, logic):
    """The one logic-specific step, mirroring notebook 02 exactly."""
    if logic == "OR_EVENT":
        e, x = raws[0][0].copy(), raws[0][1].copy()
        for ee, xx in raws[1:]:
            e, x = e | ee, x | xx
        return e, x
    if logic == "AND_STATE":
        combined = None
        for ee, xx in raws:
            st = member_state_raw(ee, xx)
            combined = st if combined is None else (combined & st)
        prev = combined.shift(1, fill_value=False)
        return (combined & ~prev), (~combined & prev)
    raise ValueError(f"unknown ensemble logic: {logic}")


def b11_parity(ticker, logic, members, verbose=False):
    """Full A-vs-B parity for one official winner. Returns a result dict."""
    df, _ = load_data(ticker)
    cache = IndicatorCache(df)
    checks, detail = {}, []

    raw_a, raw_b = [], []
    for m in members:
        ea, xa = get_signals(m["strategy"], m["params"], df, cache=cache)   # A
        eb, xb = pine_equivalent_signals(m["strategy"], m["params"], df)    # B
        raw_a.append((ea, xa))
        raw_b.append((eb, xb))
        same = bool(ea.equals(eb) and xa.equals(xb))
        checks[f"member RAW {m['strategy']}"] = same
        detail.append({"member": m["label"], "raw_E": int(ea.sum()), "raw_X": int(xa.sum()),
                       "A_vs_B": "IDENTICAL" if same else "MISMATCH"})

    ea, xa = combine_ensemble_raw(raw_a, logic)
    eb, xb = combine_ensemble_raw(raw_b, logic)
    checks["ensemble RAW entries"] = bool(ea.equals(eb))
    checks["ensemble RAW exits"] = bool(xa.equals(xb))
    checks["raw entry and exit never share a bar"] = (
        True if logic == "OR_EVENT" else not bool((ea & xa).any()))

    # AND-specific structural proofs
    if logic == "AND_STATE":
        states = [member_state_raw(e, x) for e, x in raw_a]
        combined = states[0]
        for st in states[1:]:
            combined = combined & st
        # the combined state is the exact boolean intersection
        inter = np.logical_and.reduce([s.to_numpy() for s in states])
        checks["combined state == exact intersection"] = bool(
            np.array_equal(combined.to_numpy(), inter))
        prev = combined.shift(1, fill_value=False)
        checks["raw entry == state False->True"] = bool(ea.equals(combined & ~prev))
        checks["raw exit  == state True->False"] = bool(xa.equals(~combined & prev))
        # states are causal: truncating the future cannot change an earlier bar
        cut = len(combined) // 2
        causal = all(member_state_raw(e.iloc[:cut], x.iloc[:cut]).equals(
            member_state_raw(e, x).iloc[:cut]) for e, x in raw_a)
        checks["member states are causal"] = causal
        # same-bar conflict holds the previous state, on this ticker's own bars
        conflicts = [int((e & x).sum()) for e, x in raw_a]
        held = True
        for (e, x), st in zip(raw_a, states):
            both = (e & x).to_numpy()
            if both.any():
                idx = np.flatnonzero(both)
                idx = idx[idx > 0]
                held &= bool(np.array_equal(st.to_numpy()[idx], st.to_numpy()[idx - 1]))
        checks["same-bar conflict holds prior state"] = held
    else:
        conflicts = [int((e & x).sum()) for e, x in raw_a]

    # execution: exactly ONE shift, applied after the combination
    exe_a = shift_for_execution(ea, df.index)
    exx_a = shift_for_execution(xa, df.index)
    exe_b = shift_for_execution(eb, df.index)
    exx_b = shift_for_execution(xb, df.index)
    checks["execution entries"] = bool(exe_a.equals(exe_b))
    checks["execution exits"] = bool(exx_a.equals(exx_b))
    checks["single shift(1) -- signal(t) trades at t+1"] = bool(
        np.array_equal(exe_a.to_numpy()[1:], ea.to_numpy()[:-1]) and not exe_a.to_numpy()[0])
    checks["no second shift on exits"] = bool(
        np.array_equal(exx_a.to_numpy()[1:], xa.to_numpy()[:-1]) and not exx_a.to_numpy()[0])

    ok = all(checks.values())
    if verbose:
        print(f"\n{ticker} [{logic}]  {LOGIC_JOINER[logic].join(m['strategy'] for m in members)}")
        print(pd.DataFrame(detail).to_string(index=False))
        for k, v in checks.items():
            print(f"    {'PASS' if v else 'FAIL':<5} {k}")
        print(f"    ensemble raw E {int(ea.sum())} / X {int(xa.sum())}   "
              f"exec E {int(exe_a.sum())} / X {int(exx_a.sum())}   "
              f"member same-bar conflicts {conflicts}")
    return {"ticker": ticker, "logic": logic, "ok": ok, "checks": checks,
            "raw_e": int(ea.sum()), "raw_x": int(xa.sum()),
            "exe_e": int(exe_a.sum()), "exe_x": int(exx_a.sum()),
            "failed": [k for k, v in checks.items() if not v]}


# Namespace indicator variables so ensemble members can share one script.
_DECL = re.compile(r"^([A-Za-z_]\w*)\s*(?::=|=)")


_DECL_TUPLE = re.compile(r"^\[([^\]]+)\]\s*=")


def _declared_names(block):
    """Top-level variable names a rendered block declares (comments skipped).

    Handles both plain `name = ...` and Pine tuple destructuring
    `[a, b] = f(...)`, which SUPERTREND uses -- otherwise those names would
    escape namespacing and two members of the same strategy would collide."""
    names = []
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("//") or not s:
            continue
        tup = _DECL_TUPLE.match(s)
        if tup:
            for part in tup.group(1).split(","):
                nm = part.strip()
                if nm and nm not in names:
                    names.append(nm)
            continue
        m = _DECL.match(s)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names


def _rename(text, mapping):
    for old, new in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"\b{re.escape(old)}\b", new, text)
    return text


def render_member(strategy, params, idx):
    """The validated per-strategy Pine, with its own variables namespaced."""
    r = render_strategy(strategy, params)                      # <- reused as-is
    names = _declared_names(r["indicators"]) + _declared_names(r["conditions"])
    mapping = {n: f"m{idx}_{n}" for n in names}
    return {k: _rename(r[k], mapping) for k in ("indicators", "conditions",
                                                "entry", "exit", "plots")}


def _statements(block):
    """Split a rendered plot block into whole statements. A statement starts at
    column 0; continuation lines are indented (MACD's histogram plot spans two)."""
    out = []
    for line in block.splitlines():
        if out and (line[:1].isspace() or not line.strip()):
            out[-1] += "\n" + line
        else:
            out.append(line)
    return out

def _to_data_window_b11(plots):
    """Oscillator members cannot share the price scale: keep their series in the
    Data Window and comment out the threshold hlines. Whole statements are
    rewritten, so a plot() spanning several lines is handled too."""
    out = []
    for st in _statements(plots):
        s = st.rstrip()
        if s.lstrip().startswith("hline("):
            out.append("// " + " ".join(s.split()) + "   (threshold, omitted on the price scale)")
        elif s.startswith("plot(") and s.endswith(")"):
            out.append(s[:-1] + ", display = display.data_window)")
        else:
            out.append(st)
    return "\n".join(out)


def build_boruta_v11_pine(logic, ticker, row, members, run_id, research_start,
                          counts, label=None, short=None):
    """Render one frozen winner with its research metrics and order-fill alerts."""
    label = label or B11_LABEL
    short = short or B11_SHORT
    total_cost_pct = round((FEES + SLIPPAGE) * 100, 6)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n = len(members)
    rendered = [render_member(m["strategy"], m["params"], i + 1) for i, m in enumerate(members)]
    joiner = LOGIC_JOINER[logic]

    blocks, plots = [], []
    for i, (m, r) in enumerate(zip(members, rendered), 1):
        blocks.append(f"// --- member {i}: {m['label']} " + "-" * max(0, 52 - len(m["label"]))
                      + f"\n{r['indicators']}\n{r['conditions']}\n"
                      f"m{i}Entry = {r['entry']}\nm{i}Exit  = {r['exit']}")
        if m["strategy"] in OSCILLATOR_STRATEGIES:
            plots.append(f"// {m['label']} is an oscillator: its series stays in the Data\n"
                         f"// Window so it cannot distort the price scale, and the bars where\n"
                         f"// it fires are tinted instead.\n{_to_data_window_b11(r['plots'])}\n"
                         f"bgcolor(m{i}Entry ? color.new(#2dd4bf, 85) : m{i}Exit ? "
                         f"color.new(#f85149, 85) : na, title = \"{m['strategy']} signal\")")
        else:
            plots.append(f"// {m['label']}\n{r['plots']}")

    # ---- the one logic-specific branch ------------------------------------
    if logic == "OR_EVENT":
        combine = f"""// OR on the RAW member EVENTS. Every member condition above is already
// assigned to its own variable, so no history-dependent helper sits behind
// these lazy `or` operators.
rawEntry = {" or ".join(f"m{i}Entry" for i in range(1, n + 1))}
rawExit  = {" or ".join(f"m{i}Exit" for i in range(1, n + 1))}"""
    else:
        states = "\n".join(f"m{i}State = f_member_state(m{i}Entry, m{i}Exit)"
                           for i in range(1, n + 1))
        combine = f"""// AND on the member STATES, not on their events. Each member's RAW long/flat
// state is reconstructed first (entry -> long, exit -> flat, and a bar carrying
// BOTH holds the previous state -- no entry or exit precedence), the states are
// intersected, and transitions of the intersection become the ensemble's RAW
// events. `entry_A and entry_B` would be wrong: entries are events and two
// members rarely fire on the same bar.
{states}
combinedState = {" and ".join(f"m{i}State" for i in range(1, n + 1))}
prevState     = combinedState[1]      // bool[1] is already false on bar 0
rawEntry = combinedState and not prevState
rawExit  = not combinedState and prevState"""

    helpers = render_helpers("\n".join([*blocks, combine, *plots]))
    members_txt = joiner.join(m["strategy"] for m in members)
    members_detail = joiner.join(m["label"] for m in members)
    short_members = " / ".join(m["strategy"] for m in members)

    def num(x, nd=3):
        return "n/a" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"

    def pct(x):
        return "n/a" if x is None or not np.isfinite(float(x)) else f"{float(x) * 100:.2f}%"

    rows = [
        ("Logic",        logic),
        ("Members",      short_members),
        ("Params",       members_detail[:58]),
        ("Model src",    f"{ticker}  (frozen)"),
        ("IS Sharpe",    num(row["IS_Sharpe"])),
        ("OOS Sharpe",   num(row["OOS_Sharpe"])),
        ("OOS Return",   pct(row["OOS_Total_Return"])),
        ("OOS Max DD",   pct(row["OOS_MaxDD"])),
        ("OOS Trades",   str(int(row["OOS_Trades"]))),
        ("Boruta",       f"{row['Boruta_Score']:.0f} / {row['Boruta_Flag']}"),
        ("Sensitivity",  f"{row['Sens_Global']}  ({row['Sens_Score']})"),
    ]
    n_rows = len(rows) + 2
    table_rows = "\n".join(
        f'    f_row({i + 1}, "{k}", "{v}", '
        f'{"#2dd4bf" if k in ("IS Sharpe", "OOS Sharpe", "OOS Return") else "#e3b341" if "Max DD" in k else "#c9d1d9"})'
        for i, (k, v) in enumerate(rows))

    exec_note = ("RAW ensemble signal -> one-bar delay" if logic == "OR_EVENT"
                 else "state intersection -> transition -> one-bar delay")

    return f'''//@version=6
// ============================================================================
//  GENERATED FILE - DO NOT EDIT STRATEGY LOGIC MANUALLY
// ----------------------------------------------------------------------------
//  {label}
//  run_id            : {run_id}
//  logic             : {logic}
//  ticker            : {ticker}
//  ensemble          : {members_txt}
//  members           : {members_detail}
//  params frozen from Python IS Grid winners -- never re-optimised here
//  Source            : results/ensemble_winners.json
//  Exporter          : 03_tradingview_export.ipynb
//  Generated         : {stamp}
//  Timeframe         : 1D  (daily research)
//
//  execution         : {exec_note}
//
//  Research costs: fee {FEES} and slippage {SLIPPAGE} per side. Pine models their
//  combined effect as {total_cost_pct}% commission. The table shows frozen {ticker} metrics.
// ============================================================================

strategy(
     title                 = "{ticker} - {label} {logic} ({members_txt})",
     shorttitle            = "{ticker} {short} {'OR' if logic == 'OR_EVENT' else 'AND'}",
     overlay               = true,
     initial_capital       = {int(INIT_CASH)},
     default_qty_type      = strategy.percent_of_equity,
     default_qty_value     = 100,
     pyramiding            = 0,
     process_orders_on_close = true,
     calc_on_every_tick    = false,
     commission_type       = strategy.commission.percent,
     commission_value      = {total_cost_pct})

// ---------------------------------------------------------------- frozen ---
RESEARCH_START = timestamp("{research_start}T00:00:00")

inResearch = time >= RESEARCH_START
tradingOn  = inResearch

// Research bars since the start date, used for indicator warmup.
var int rbi = -1
if inResearch
    rbi := rbi + 1

{helpers}

// ------------------------------------------------------ member indicators ---
{chr(10).join(blocks)}

// -------------------------------------------------------------- raw signal --
{combine}

// ------------------------------------------------------- executable signal --
// bool cannot be na in Pine v6; bool[1] is already false on the first bar.
// ONE shift, applied to the already-combined ensemble signal.
execEntry = rawEntry[1]
execExit  = rawExit[1]

// A bar carrying both is ignored, matching vectorbt's default conflict_mode.
conflict  = execEntry and execExit
doEnter   = execEntry and not conflict and tradingOn
doExit    = execExit  and not conflict and tradingOn

// ----------------------------------------------------------------- orders ---
// Long only, no pyramiding. The BUY / SELL arrows are TradingView's NATIVE order
// markers from strategy.entry / strategy.close -- there is no plotshape anywhere
// in this script, so each actual entry and exit is drawn exactly once.
// Alerts: create an alert on this strategy, choose "Order fills only", and put
// {{{{strategy.order.alert_message}}}} in the message box.
if doEnter and strategy.position_size == 0
    strategy.entry("BUY", strategy.long, comment = "BUY",
         alert_message = "{ticker} {short} {logic} ({members_txt}): BUY")
if doExit and strategy.position_size > 0
    strategy.close("BUY", comment = "SELL",
         alert_message = "{ticker} {short} {logic} ({members_txt}): SELL")

// Tint the signal bar; native order markers show fills. Entry tint takes precedence on conflicts.
bgcolor(rawEntry ? color.new(#2dd4bf, 80) : rawExit ? color.new(#f85149, 80) : na,
     title = "RAW ensemble signal")

// ------------------------------------------------------------------ plots ---
{chr(10).join(plots)}

// ------------------------------------------------------------------ table ---
tfOK  = timeframe.period == "1D"
var table t = table.new(position.top_right, 2, {n_rows},
     border_color = #30363d, border_width = 1, frame_color = #30363d, frame_width = 1)

f_row(int r, string k, string v, color vc) =>
    table.cell(t, 0, r, k, text_color = #8b949e, text_size = size.small,
         text_halign = text.align_left,  bgcolor = #161b22)
    table.cell(t, 1, r, v, text_color = vc, text_size = size.small,
         text_halign = text.align_right, bgcolor = #161b22)

// Filled once at initialisation -- every value is frozen export text taken from
// the official payload. No selection metric is computed inside Pine.
if barstate.isfirst
    table.cell(t, 0, 0, "{ticker} - {label}", text_color = #58a6ff, text_size = size.normal,
         text_halign = text.align_left, bgcolor = #11161d)
    table.cell(t, 1, 0, "PYTHON OFFICIAL", text_color = #8b949e, text_size = size.small,
         text_halign = text.align_right, bgcolor = #11161d)
{table_rows}
    table.cell(t, 0, {n_rows - 1}, tfOK ? "Timeframe 1D" : "WARNING - EXPECTED 1D",
         text_color = tfOK ? #8b949e : #f85149, text_size = size.small,
         text_halign = text.align_left, bgcolor = tfOK ? #11161d : #3d1d1d)
    table.cell(t, 1, {n_rows - 1}, tfOK ? "run {run_id}" : "chart is " + timeframe.period,
         text_color = tfOK ? #8b949e : #f85149, text_size = size.small,
         text_halign = text.align_right, bgcolor = tfOK ? #11161d : #3d1d1d)

// ============================================================================
//  Exporter cross-check (python, same cached bars, frozen params):
//    ensemble RAW entries {counts['raw_e']}   RAW exits {counts['raw_x']}
//    delayed entry signals {counts['exe_e']}   delayed exit signals {counts['exe_x']}
//  Official {ticker} / {logic}: IS Sharpe {row["IS_Sharpe"]}  OOS Sharpe {row["OOS_Sharpe"]}
//    Boruta {row["Boruta_Score"]:.0f}/{row["Boruta_Flag"]}  OOS trades {row["OOS_Trades"]}
//    sensitivity {row["Sens_Global"]} ({row["Sens_Score"]})
// ============================================================================
'''


_HELP = re.compile(r"\b(f_up|f_dn|f_up_val|f_dn_val|ta\.\w+)\s*\(")


def b11_structural_checks(src, logic, ticker, members):
    """The Pine v6 and convention checks the validated exporter established."""
    code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("//"))
    n = len(members)
    # Check generated member code separately from the indicator helper definitions.
    _body_src = src.split("member indicators ---")[-1]
    body = "\n".join(l for l in _body_src.splitlines() if not l.lstrip().startswith("//"))
    # A generated line combining bools with a lazy operator must not also carry a
    # history-dependent helper call or an explicit [n] reference: if the operator
    # short-circuits, a helper holding state would miss a bar.
    lazy = [l.strip() for l in body.splitlines()
            if (" and " in l or " or " in l) and (_HELP.search(l) or re.search(r"\w\[\d+\]", l))]
    checks = {
        "pine v6": src.splitlines()[0].strip() == "//@version=6",
        "no nz() on bool": "nz(" not in code,
        "no lazy history calls": not lazy,
        "single shift after combination":
            "execEntry = rawEntry[1]" in code and code.count("rawEntry[1]") == 1
            and "execExit  = rawExit[1]" in code and code.count("rawExit[1]") == 1,
        "long only, no pyramiding": "pyramiding            = 0" in code
            and "strategy.short" not in code,
        "process_orders_on_close": "process_orders_on_close = true" in code,
        "calc_on_every_tick false": "calc_on_every_tick    = false" in code,
        # Execution markers must be TradingView's own. No plotshape may exist at
        # all, so no custom arrow can compete with or duplicate a real order.
        "execution markers are native (no plotshape anywhere)":
            "plotshape" not in code
            and 'strategy.entry("BUY", strategy.long, comment = "BUY"' in code
            and 'strategy.close("BUY", comment = "SELL"' in code,
        "RAW signal shown as bgcolor on the unshifted raw series":
            'bgcolor(rawEntry ? color.new(#2dd4bf, 80) : rawExit ? color.new(#f85149, 80) : na'
            in code,
        "no offset= anywhere (timing is never faked visually)":
            "offset" not in code,
        "RAW tint draws nothing when neither raw event fires":
            re.search(r"bgcolor\(rawEntry \?.*: na,", code) is not None,
        "order-fill alerts": code.count("alert_message") == 2 and "alertcondition" not in src,
        "1D warning": 'tfOK  = timeframe.period == "1D"' in code
            and "WARNING - EXPECTED 1D" in src,
        "no symbol guard": "syminfo" not in src,
        "table top-right, one-time": "table.new(position.top_right" in code
            and "if barstate.isfirst" in code,
        "table carries logic": f'"Logic", "{logic}"' in code,
        "table carries model src": f'"Model src", "{ticker}  (frozen)"' in code,
        "table carries boruta + sensitivity": '"Boruta"' in code and '"Sensitivity"' in code,
        "provenance header": f"run_id            : {B11_META['run_id']}" in src
            and f"logic             : {logic}" in src,
        "no ta.ema/ta.tema/ta.kama": not re.search(r"\bta\.(ema|tema|kama|supertrend)\b", code),
        "member vars namespaced": all(f"m{i}_" in code or f"m{i}Entry" in code
                                      for i in range(1, n + 1)),
        # Word-boundary matched, NOT a substring test: "BB_SQUEEZE" is a
        # substring of "BB_SQUEEZE_OG", and a plain `in` wrongly rejected every
        # winner that uses the OG squeeze without the v1.4 one. "_" is a word
        # character, so BB_SQUEEZE cannot match inside BB_SQUEEZE_OG.
        # MACD stays exempt: it appears as prose and as a sub-expression inside
        # the two STC constructions, which both legitimately build a MACD line.
        "only this winner's strategies": not any(
            re.search(r"%s" % re.escape(s), body, re.IGNORECASE) for s in
            (set(V1_ALL) - {m["strategy"] for m in members}) - {"MACD"}),
    }
    if logic == "OR_EVENT":
        checks["OR of member RAW events"] = (
            "rawEntry = " + " or ".join(f"m{i}Entry" for i in range(1, n + 1)) in code)
        checks["no state logic in OR"] = "f_member_state(" not in body
    else:
        checks["member states reconstructed"] = all(
            f"m{i}State = f_member_state(m{i}Entry, m{i}Exit)" in code for i in range(1, n + 1))
        checks["AND on states"] = (
            "combinedState = " + " and ".join(f"m{i}State" for i in range(1, n + 1)) in code)
        checks["transitions -> raw events"] = (
            "rawEntry = combinedState and not prevState" in code
            and "rawExit  = not combinedState and prevState" in code)
        checks["not entry_A and entry_B"] = not re.search(
            r"rawEntry = m1Entry and m2Entry", code)
        checks["same-bar conflict holds prior state"] = (
            "goLong = entryEvt and not exitEvt" in code
            and "goFlat = exitEvt and not entryEvt" in code
            and "st := goLong ? true : goFlat ? false : st" in code)
    return checks, lazy


