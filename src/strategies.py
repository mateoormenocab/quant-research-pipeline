"""Signal library: how each strategy turns prices into entry and exit signals.

Copied verbatim from the original research notebook (SHARED_SIGNAL_LIBRARY_V1).
Signals are raw and unshifted; the one-bar execution delay is applied in backtest.py.
"""
import hashlib
import itertools

import numpy as np
import pandas as pd
import talib
import vectorbt as vbt

from .settings import (BB_SQUEEZE_LOOKBACK, BB_SQUEEZE_RECENCY, STC_MIDDLE_LEVEL,
                       TEMA_MIN_GAP, TEMA_SAMPLE_FRAC, TEMA_SAMPLE_METHOD,
                       TEMA_SAMPLE_SEED)

# ============================================================================
# CANONICAL SIGNAL LIBRARY  --  SHARED_SIGNAL_LIBRARY_V1
# ----------------------------------------------------------------------------
# Single source of truth for how every V1 strategy turns price data into raw
# entry/exit signals. `02_boruta_ensemble.ipynb` loads THIS cell verbatim out of
# this notebook file, so the two notebooks cannot drift apart.
#
# Contract:
#   get_signals(strategy, params, data, cache=None) -> (entries_raw, exits_raw)
#     * data    : DataFrame with float columns Close / High / Low
#     * params  : tuple, in PARAM_NAMES[strategy] order
#     * returns : RAW, UNSHIFTED bool Series aligned to data.index
#
# The shift(1) that moves a signal observed at t into an execution at t+1 is
# applied downstream, exactly once, by the backtest engine -- never here.
#
# TEMA = Triple-EMA Crossover.
# Three ordinary EMAs.
# NOT Triple Exponential Moving Average.
# ============================================================================

PARAM_NAMES = {
    "TEMA":          ("ema1", "ema2", "ema3"),
    "EMA_DUAL":      ("fast", "slow"),
    "SMA_DUAL":      ("fast", "slow"),
    "MACD":          ("fast", "slow", "signal"),
    # SCHAFF_STC is Doug Schaff's original Trend Cycle: three structural
    # parameters only. The 50 midline is fixed methodology, not a parameter.
    "SCHAFF_STC":    ("fast_length", "slow_length", "cycle_length"),
    # STC_REGIME is the project's own custom STC regime, with optimised
    # entry/exit levels. It is a REGISTERED strategy in its own right -- not a
    # superseded draft of SCHAFF_STC. Both are researched; Boruta decides.
    "STC_REGIME":    ("fast_length", "slow_length", "cycle_length", "entry_level", "exit_level"),
    "BB_BOUNCE":     ("period", "std"),
    # Two registered Bollinger squeezes. BB_SQUEEZE_OG is the original; its
    # definition is frozen. BB_SQUEEZE is the v1.4 redefinition. They share a
    # parameter grid and nothing else.
    "BB_SQUEEZE_OG": ("period", "std"),
    "BB_SQUEEZE":    ("period", "std"),
    "GOLDEN_CROSS":  ("fast", "slow"),
    "SMA200_REGIME": ("period",),
    "DONCHIAN":      ("entry_period", "exit_period"),
    "SUPERTREND":    ("atr_period", "multiplier"),
    "DOUBLE_KAMA":   ("fast", "slow"),
}

V1_STRATEGIES = tuple(PARAM_NAMES.keys())

# BB_SQUEEZE_OG regime definition -- FIXED, deliberately not optimised.
# These are the ORIGINAL squeeze constants. They are not legacy: BB_SQUEEZE_OG
# is a registered strategy and these define it. Changing them would redefine a
# published strategy, which the project's versioning rule forbids -- a changed
# definition gets a NEW key instead.
BB_SQUEEZE_OG_LOOKBACK = 126
BB_SQUEEZE_OG_QUANTILE = 0.20
# Retained aliases: archived studies persisted these names in their config.
LEGACY_SQUEEZE_LOOKBACK = BB_SQUEEZE_OG_LOOKBACK
LEGACY_SQUEEZE_QUANTILE = BB_SQUEEZE_OG_QUANTILE

# --- Bollinger standard deviation, PER STRATEGY -----------------------------
# The two Bollinger strategies do NOT share a standard-deviation convention,
# and must not: changing one would silently redefine the other.
#
#   BB_BOUNCE     ddof=1  the sample sd. The definition every BB_BOUNCE
#                         result was computed with, from V1 onward. Frozen.
#   BB_SQUEEZE_OG ddof=1  the same sample sd. The original squeeze. Frozen.
#   BB_SQUEEZE    ddof=0  the population sd, the convention in Bollinger's
#                         published BandWidth/Squeeze definition. This is the
#                         v1.4 redefinition, and it applies to THIS KEY ONLY.
#
# They are declared in this cell rather than the configuration cell because
# this cell is copied verbatim into notebook 02, notebook 03 and the daily
# monitor; a constant declared here travels with the code that reads it and
# cannot go missing in a consumer. bbands() takes ddof as a REQUIRED argument
# so that no call site can inherit the wrong convention by omission.
BB_BOUNCE_STD_DDOF = 1
BB_SQUEEZE_OG_STD_DDOF = 1
BB_SQUEEZE_STD_DDOF = 0


class IndicatorCache:
    """Memoises indicators for one price frame.

    Every strategy reads its indicators through this cache, so the fast batched
    grid search and a one-off single-combination call run the SAME code and
    return bit-identical series. Memoisation is the only difference.
    """

    def __init__(self, data):
        self.data = data
        self.close = data["Close"].astype(float)
        self.high = data["High"].astype(float)
        self.low = data["Low"].astype(float)
        self.index = self.close.index
        self._memo = {}

    def _cached(self, key, build):
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def _flat(self, values):
        return pd.Series(np.asarray(values).flatten(), index=self.index)

    # --- moving averages --------------------------------------------------
    def ema(self, window):
        return self._cached(("ema", int(window)),
                            lambda: self._flat(vbt.MA.run(self.close, int(window), ewm=True).ma.values))

    def sma(self, window):
        return self._cached(("sma", int(window)),
                            lambda: self._flat(vbt.MA.run(self.close, int(window), ewm=False).ma.values))

    # --- MACD (TA-Lib, the project standard) ------------------------------
    def macd(self, fast, slow, signal):
        def build():
            line, sig, _ = talib.MACD(self.close.values.astype(float),
                                      fastperiod=int(fast), slowperiod=int(slow),
                                      signalperiod=int(signal))
            return pd.Series(line, index=self.index), pd.Series(sig, index=self.index)
        return self._cached(("macd", int(fast), int(slow), int(signal)), build)

    # --- Schaff Trend Cycle ------------------------------------------------
    def stc(self, fast_length, slow_length, cycle_length):
        """STC exactly as implemented in TEMA-TEMPLATE_adjusted6_warmup.ipynb
        (cell 3), generalised from its hard-coded (12, 26, 10) to parameters."""
        def build():
            c = self.close.values.astype(float)
            macd_line = talib.EMA(c, timeperiod=int(fast_length)) - talib.EMA(c, timeperiod=int(slow_length))
            cyc = int(cycle_length)
            smooth = talib.EMA(talib.EMA(macd_line, timeperiod=cyc), timeperiod=cyc)
            hi = talib.MAX(smooth, timeperiod=cyc)
            lo = talib.MIN(smooth, timeperiod=cyc)
            rng = hi - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                k = 100.0 * ((smooth - lo) / np.where(rng == 0, np.nan, rng))
            return pd.Series(k, index=self.index)
        return self._cached(("stc", int(fast_length), int(slow_length), int(cycle_length)), build)

    # --- Schaff Trend Cycle (Doug Schaff, original) ------------------------
    def schaff_stc(self, fast_length, slow_length, cycle_length, factor=0.5):
        """Doug Schaff's Trend Cycle, his published double-stochastic form.

            1  macd = EMA(fast) - EMA(slow)
            2  %K   = stochastic of macd over `cycle`
            3  %D   = %D[-1] + factor * (%K - %D[-1])
            4  %KK  = stochastic of %D over the SAME `cycle`
            5  STC  = STC[-1] + factor * (%KK - STC[-1])
            6  bounded 0-100

        Each recursion is seeded with its own first finite input. When a window
        is perfectly flat the stochastic is undefined and the previous %K is
        carried forward, which is the behaviour of the published implementations.

        This is NOT the retired STC_REGIME, which smoothed the MACD with two
        EMAs and then took a SINGLE stochastic. The two are different
        indicators; STC_REGIME remains below for archived studies."""
        def build():
            c = self.close.values.astype(float)
            n = int(cycle_length)
            macd = (talib.EMA(c, timeperiod=int(fast_length))
                    - talib.EMA(c, timeperiod=int(slow_length)))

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

            stc = smooth(stoch(smooth(stoch(macd))))
            return pd.Series(np.clip(stc, 0.0, 100.0), index=self.index)
        return self._cached(("schaff", int(fast_length), int(slow_length),
                             int(cycle_length), float(factor)), build)

    # --- Bollinger bands ---------------------------------------------------
    def bbands(self, period, std, ddof):
        """middle = SMA(period); bands = middle +/- std * rolling_std(period).

        `ddof` is REQUIRED and has no default: the two Bollinger strategies use
        different conventions (BB_BOUNCE_STD_DDOF vs BB_SQUEEZE_STD_DDOF) and a
        default would let a call site silently inherit the wrong one. The cache
        key carries ddof, so both conventions can coexist on one window."""
        def build():
            p = int(period)
            middle = self.close.rolling(p).mean()
            sd = self.close.rolling(p).std(ddof=int(ddof))
            return middle, middle + float(std) * sd, middle - float(std) * sd
        return self._cached(("bb", int(period), float(std), int(ddof)), build)

    def bb_bandwidth(self, period, std, ddof):
        """Bollinger BandWidth = (upper - lower) / middle, his published form.
        A non-positive or missing middle yields NaN rather than an infinity."""
        def build():
            middle, upper, lower = self.bbands(period, std, ddof)
            return (upper - lower) / middle.where(middle > 0)
        return self._cached(("bbw", int(period), float(std), int(ddof)), build)

    def bb_squeeze_og(self, period, std):
        """The ORIGINAL squeeze: bandwidth in the bottom BB_SQUEEZE_OG_QUANTILE
        of its own trailing BB_SQUEEZE_OG_LOOKBACK-bar distribution (current bar
        included -- known at that bar's close, so no look-ahead).

        Transcribed verbatim from the definition every stored BB_SQUEEZE_OG row
        was computed with: the sample sd, the UNGUARDED (upper-lower)/middle,
        and a plain fillna(False). bb_bandwidth() is deliberately NOT reused --
        it guards a non-positive middle, which this definition never did."""
        def build():
            middle, upper, lower = self.bbands(period, std, BB_SQUEEZE_OG_STD_DDOF)
            bandwidth = (upper - lower) / middle
            thresh = bandwidth.rolling(BB_SQUEEZE_OG_LOOKBACK).quantile(
                BB_SQUEEZE_OG_QUANTILE)
            return (bandwidth <= thresh).fillna(False)
        return self._cached(("bbsq_og", int(period), float(std)), build)

    def bb_squeeze(self, period, std, ddof=BB_SQUEEZE_STD_DDOF):
        """The Squeeze: BandWidth at its lowest level of the trailing
        BB_SQUEEZE_LOOKBACK bars, Bollinger's published definition.

        The window INCLUDES the current bar, whose BandWidth is known at that
        bar's close, so there is no look-ahead. v1.3 instead marked the bottom
        quintile of a 126-bar distribution, which is a different criterion and
        flags roughly seven times as many bars."""
        def build():
            bandwidth = self.bb_bandwidth(period, std, ddof)
            low = bandwidth.rolling(BB_SQUEEZE_LOOKBACK).min()
            return (bandwidth.notna() & (bandwidth <= low)).fillna(False)
        return self._cached(
            ("bbsq", int(period), float(std), int(ddof),
             int(BB_SQUEEZE_LOOKBACK)), build)

    # --- KAMA (TA-Lib canonical) ------------------------------------------
    def kama(self, window):
        """Kaufman Adaptive MA, TA-Lib's canonical implementation. First valid
        output sits at index `window` (verified directly against TA-Lib)."""
        return self._cached(("kama", int(window)),
                            lambda: pd.Series(talib.KAMA(self.close.values.astype(float),
                                                         timeperiod=int(window)), index=self.index))

    # --- Wilder ATR --------------------------------------------------------
    def atr_wilder(self, period):
        """Wilder-smoothed ATR, written out rather than taken from a library so
        the exact initialisation is visible and reproducible in Pine later.

        True Range is causal -- current High, current Low, PREVIOUS Close -- so
        TR is undefined at bar 0. The seed is the simple mean of the first
        `period` true ranges (bars 1..period), which places the first ATR at
        index `period`; from there ATR = (prev*(period-1) + TR) / period.

        This is bit-identical to talib.ATR on the declared grid.
        """
        def build():
            n = int(period)
            h, l, cl = self.high.values, self.low.values, self.close.values
            prev_close = np.empty_like(cl)
            prev_close[0] = np.nan
            prev_close[1:] = cl[:-1]
            tr = np.maximum(h - l, np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)))
            tr[0] = np.nan                      # no previous close at bar 0
            atr = np.full(cl.shape, np.nan)
            if len(cl) > n:
                atr[n] = np.mean(tr[1:n + 1])   # seed
                for i in range(n + 1, len(cl)):
                    atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
            return pd.Series(atr, index=self.index)
        return self._cached(("atr", int(period)), build)

    # --- Supertrend (canonical TradingView recurrence) --------------------
    def supertrend(self, atr_period, multiplier):
        """-> (supertrend line, direction), direction +1 bullish / -1 bearish.

            HL2         = (High + Low) / 2
            basic upper = HL2 + multiplier * ATR
            basic lower = HL2 - multiplier * ATR

        Final bands carry forward unless they tighten or price broke the
        previous band:

            final lower = basic lower if basic lower > prev final lower
                                      or prev close < prev final lower
                          else prev final lower
            final upper = basic upper if basic upper < prev final upper
                                      or prev close > prev final upper
                          else prev final upper

        FROZEN INITIALISATION: at the first bar where ATR is defined (index
        `atr_period`) both final bands take their basic values and the state is
        BEARISH, i.e. the line is the upper band. This mirrors TradingView's
        `na(atr[1]) -> downtrend` branch, and means no entry is fabricated at
        the start: the first flip observed is a real one. Before that bar
        direction is 0 and no signal can fire.

        Every step reads only the current bar and the previous state, so
        truncating the future cannot change any past value.
        """
        def build():
            n, m = int(atr_period), float(multiplier)
            atr = self.atr_wilder(n).values
            cl = self.close.values
            hl2 = (self.high.values + self.low.values) / 2.0
            basic_up, basic_dn = hl2 + m * atr, hl2 - m * atr

            size = len(cl)
            fu = np.full(size, np.nan)
            fl = np.full(size, np.nan)
            st = np.full(size, np.nan)
            direction = np.zeros(size, dtype=np.int8)     # 0 = not yet initialised

            start = n                                     # first defined ATR
            if size > start:
                fu[start], fl[start] = basic_up[start], basic_dn[start]
                direction[start], st[start] = -1, fu[start]
                for i in range(start + 1, size):
                    fl[i] = (basic_dn[i] if (basic_dn[i] > fl[i - 1] or cl[i - 1] < fl[i - 1])
                             else fl[i - 1])
                    fu[i] = (basic_up[i] if (basic_up[i] < fu[i - 1] or cl[i - 1] > fu[i - 1])
                             else fu[i - 1])
                    if direction[i - 1] == -1:            # bearish: line is the upper band
                        direction[i] = 1 if cl[i] > fu[i] else -1
                    else:                                 # bullish: line is the lower band
                        direction[i] = -1 if cl[i] < fl[i] else 1
                    st[i] = fl[i] if direction[i] == 1 else fu[i]
            return pd.Series(st, index=self.index), pd.Series(direction, index=self.index)
        return self._cached(("supertrend", int(atr_period), float(multiplier)), build)

    # --- Donchian channel (strictly prior bars -> no look-ahead) -----------
    def donchian(self, entry_period, exit_period):
        def build():
            upper = self.high.shift(1).rolling(int(entry_period)).max()
            lower = self.low.shift(1).rolling(int(exit_period)).min()
            return upper, lower
        return self._cached(("donch", int(entry_period), int(exit_period)), build)


def get_signals(strategy, params, data, cache=None):
    """Raw (unshifted) entries/exits for one strategy and one parameter tuple."""
    c = cache if cache is not None else IndicatorCache(data)
    idx = c.index

    if strategy == "TEMA":
        # TEMA = Triple-EMA Crossover: three ordinary EMAs (vbt.MA ewm=True) and
        # the OR of their pairwise crossovers. NOT a Triple Exponential Moving
        # Average (3*EMA1 - 3*EMA2 + EMA3) -- the maths below is the definition.
        e1, e2, e3 = params
        ma1, ma2, ma3 = c.ema(e1), c.ema(e2), c.ema(e3)
        entries = (ma1.vbt.crossed_above(ma2) | ma1.vbt.crossed_above(ma3) | ma2.vbt.crossed_above(ma3))
        exits = (ma1.vbt.crossed_below(ma2) | ma1.vbt.crossed_below(ma3) | ma2.vbt.crossed_below(ma3))

    elif strategy == "EMA_DUAL":
        f, s = params
        maf, mas = c.ema(f), c.ema(s)
        entries = maf.vbt.crossed_above(mas)
        exits = maf.vbt.crossed_below(mas)

    elif strategy == "SMA_DUAL":
        f, s = params
        maf, mas = c.sma(f), c.sma(s)
        entries = maf.vbt.crossed_above(mas)
        exits = maf.vbt.crossed_below(mas)

    elif strategy == "MACD":
        f, s, sig = params
        line, signal_line = c.macd(f, s, sig)
        entries = line.vbt.crossed_above(signal_line)
        exits = line.vbt.crossed_below(signal_line)

    elif strategy == "SCHAFF_STC":
        # Regime by the fixed 50 midline: above is LONG, below is FLAT. No
        # rising filter, no 25/75 levels, no optimised threshold.
        fl, sl, cl = params
        k = c.schaff_stc(fl, sl, cl)
        entries = k.vbt.crossed_above(float(STC_MIDDLE_LEVEL))
        exits = k.vbt.crossed_below(float(STC_MIDDLE_LEVEL))

    elif strategy == "STC_REGIME":
        fl, sl, cl, entry_level, exit_level = params
        k = c.stc(fl, sl, cl)
        entries = k.vbt.crossed_above(float(entry_level))
        exits = k.vbt.crossed_below(float(exit_level))

    elif strategy == "BB_BOUNCE":
        # ddof=1, the ORIGINAL definition. BB_BOUNCE was never part of the v1.4
        # Bollinger change -- only BB_SQUEEZE was.
        period, std = params
        middle, _upper, lower = c.bbands(period, std, BB_BOUNCE_STD_DDOF)
        entries = (c.close.shift(1) <= lower.shift(1)) & (c.close > lower)
        exits = c.close.vbt.crossed_above(middle)

    elif strategy == "BB_SQUEEZE_OG":
        # The ORIGINAL squeeze breakout, frozen. Entry needs a squeeze on the
        # PREVIOUS bar only -- no recency window -- and the sample sd.
        period, std = params
        middle, upper, _lower = c.bbands(period, std, BB_SQUEEZE_OG_STD_DDOF)
        squeezed = c.bb_squeeze_og(period, std)
        entries = (squeezed.shift(1).fillna(False).astype(bool)
                   & c.close.vbt.crossed_above(upper))
        exits = c.close.vbt.crossed_below(middle)

    elif strategy == "BB_SQUEEZE":
        # v1.4: a squeeze must have occurred in the PREVIOUS BB_SQUEEZE_RECENCY
        # completed bars. The breakout bar never counts as its own squeeze --
        # the shift(1) comes first, then the window. The exit is unchanged.
        period, std = params
        middle, upper, _lower = c.bbands(period, std, BB_SQUEEZE_STD_DDOF)
        squeezed = c.bb_squeeze(period, std, BB_SQUEEZE_STD_DDOF)
        recent = (squeezed.shift(1).fillna(False).astype(int)
                  .rolling(BB_SQUEEZE_RECENCY, min_periods=1).max()
                  .fillna(0).astype(bool))
        entries = recent & c.close.vbt.crossed_above(upper)
        exits = c.close.vbt.crossed_below(middle)

    elif strategy == "GOLDEN_CROSS":
        f, s = params
        maf, mas = c.sma(f), c.sma(s)
        entries = maf.vbt.crossed_above(mas)
        exits = maf.vbt.crossed_below(mas)

    elif strategy == "SMA200_REGIME":
        (period,) = params
        ma = c.sma(period)
        entries = c.close.vbt.crossed_above(ma)
        exits = c.close.vbt.crossed_below(ma)

    elif strategy == "DONCHIAN":
        entry_period, exit_period = params
        upper, lower = c.donchian(entry_period, exit_period)
        entries = c.close.vbt.crossed_above(upper)
        exits = c.close.vbt.crossed_below(lower)

    elif strategy == "SUPERTREND":
        # Direction flips only: bearish -> bullish enters, bullish -> bearish
        # exits. No extra price crossover, no filter. direction is 0 before the
        # state is initialised, so no signal can fire there.
        atr_period, multiplier = params
        _line, direction = c.supertrend(atr_period, multiplier)
        prev_direction = direction.shift(1)
        entries = (direction == 1) & (prev_direction == -1)
        exits = (direction == -1) & (prev_direction == 1)

    elif strategy == "DOUBLE_KAMA":
        f, s = params
        kf, ks = c.kama(f), c.kama(s)
        entries = kf.vbt.crossed_above(ks)
        exits = kf.vbt.crossed_below(ks)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    entries = pd.Series(np.asarray(entries).flatten(), index=idx).fillna(False).astype(bool)
    exits = pd.Series(np.asarray(exits).flatten(), index=idx).fillna(False).astype(bool)
    return entries, exits


def is_valid_combo(strategy, params):
    """Strategy-specific validity constraints on a parameter tuple."""
    if strategy == "TEMA":
        # v1.4 adds a STRUCTURAL minimum separation between every pair. The
        # general rule is implemented, not just the currently binding pair.
        e1, e2, e3 = params
        if not (e1 < e2 and e1 < e3):
            return False
        return (abs(e1 - e2) >= TEMA_MIN_GAP
                and abs(e1 - e3) >= TEMA_MIN_GAP
                and abs(e2 - e3) >= TEMA_MIN_GAP)
    if strategy in ("EMA_DUAL", "SMA_DUAL", "MACD", "SCHAFF_STC", "STC_REGIME",
                    "DOUBLE_KAMA"):
        return params[0] < params[1]
    if strategy == "DONCHIAN":
        entry_period, exit_period = params
        return exit_period < entry_period
    # SUPERTREND has no cross-parameter relationship: every declared
    # (atr_period, multiplier) pair is valid.
    return True


def tema_subsample(valid):
    """The deterministic TEMA_SAMPLE_FRAC subsample of an already-valid list.

    Reproducible across processes, hash randomisation and dict/set ordering:
    the ranking key is a SHA-256 digest of a fixed string, never Python's
    hash(). No market information takes part -- the sample depends only on the
    parameter tuple and the seed, so it cannot be influenced by returns.

        sort lexicographically -> rank by sha256(f"{seed}|{e1}|{e2}|{e3}")
        -> take the first N -> sort the selection lexicographically again
    """
    if TEMA_SAMPLE_METHOD != "sha256_rank_v1":
        raise ValueError(f"unknown TEMA_SAMPLE_METHOD {TEMA_SAMPLE_METHOD!r}")
    ordered = sorted(valid)
    size = round(len(ordered) * TEMA_SAMPLE_FRAC)
    ranked = sorted(ordered, key=lambda p: hashlib.sha256(
        f"{TEMA_SAMPLE_SEED}|{p[0]}|{p[1]}|{p[2]}".encode("utf-8")).hexdigest())
    return sorted(ranked[:size])


def get_combinations(strategy, grid):
    """Cartesian product of `grid` in PARAM_NAMES order, keeping valid combos.

    v1.4 pipeline for TEMA: raw product -> STRUCTURAL min-gap filter (inside
    is_valid_combo) -> deterministic subsample. Never sample first."""
    names = PARAM_NAMES[strategy]
    axes = [list(grid[n]) for n in names]
    combos = [p for p in itertools.product(*axes) if is_valid_combo(strategy, p)]
    if strategy == "TEMA":
        combos = tema_subsample(combos)
    return combos


def params_to_dict(strategy, params):
    out = {}
    for n, v in zip(PARAM_NAMES[strategy], params):
        out[n] = float(v) if isinstance(v, float) else int(v)
    return out


def params_from_dict(strategy, d):
    return tuple(d[n] for n in PARAM_NAMES[strategy])


def param_label(strategy, params):
    return f"{strategy}(" + ",".join(str(v) for v in params) + ")"


def max_lookback(strategy, params):
    """Longest history a parameter tuple needs before its signal is trustworthy.
    Used to assert WARMUP_BARS is large enough for everything that gets tested."""
    if strategy in ("TEMA", "EMA_DUAL", "SMA_DUAL", "GOLDEN_CROSS"):
        return int(max(params))
    if strategy == "SMA200_REGIME":
        return int(params[0])
    if strategy == "MACD":
        return int(params[1]) + int(params[2])
    if strategy in ("SCHAFF_STC", "STC_REGIME"):
        return int(params[1]) + 3 * int(params[2])
    if strategy == "BB_BOUNCE":
        return int(params[0])
    if strategy == "BB_SQUEEZE_OG":
        return int(params[0]) + BB_SQUEEZE_OG_LOOKBACK
    if strategy == "BB_SQUEEZE":
        return int(params[0]) + BB_SQUEEZE_LOOKBACK + BB_SQUEEZE_RECENCY
    if strategy == "DONCHIAN":
        return int(max(params)) + 1
    if strategy == "DOUBLE_KAMA":
        # TA-Lib KAMA emits its first value exactly at index `timeperiod`
        # (verified directly against TA-Lib), +1 so a crossover is observable.
        return int(max(params)) + 1
    if strategy == "SUPERTREND":
        # ATR is first defined at index atr_period; the state is initialised on
        # that bar and the earliest flip can only be observed on the next one.
        return int(params[0]) + 2
    raise ValueError(strategy)