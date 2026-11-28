"""Research settings: the methodology constants and the strategy registry.

Copied unchanged from the original research notebook (methodology v1.4), so the
showcase evaluates exactly the same strategies, grids and costs.
"""
from pathlib import Path

TEMA_MIN_GAP = 10            # every pairwise |ema_i - ema_j| must be >= this
TEMA_SAMPLE_FRAC = 0.35      # fraction of the gap-valid population evaluated
TEMA_SAMPLE_SEED = 42
TEMA_SAMPLE_METHOD = "sha256_rank_v1"   # see get_combinations() in the library

# --- Schaff Trend Cycle -----------------------------------------------------
# Doug Schaff's original double-stochastic construction. The regime threshold is
# the 50 midline and is NOT optimised: there is no entry/exit level grid.
STC_MIDDLE_LEVEL = 50

# --- Bollinger squeeze ------------------------------------------------------
# Bollinger's documented construction: BandWidth, and The Squeeze as a
# 125-period BandWidth low.
#
# The standard-deviation convention is NOT declared here. BB_BOUNCE and
# BB_SQUEEZE use different ones (ddof=1 and ddof=0 respectively) and the two
# constants live in the signal library beside bbands(), so they travel with the
# library into notebook 02, notebook 03 and the daily monitor. See
# BB_BOUNCE_STD_DDOF / BB_SQUEEZE_STD_DDOF in the next cell.
BB_SQUEEZE_LOOKBACK = 125    # BandWidth low over this many bars
BB_SQUEEZE_RECENCY = 5       # a PROJECT rule, not Bollinger's: a squeeze must
                             # have occurred in the previous N completed bars


# ============================================================================
# METHODOLOGY / ADVANCED / INTERNAL
# Usually do not edit
# ============================================================================

RUN_VERSION = "v1.0"

# --- Data -------------------------------------------------------------------
START_DATE = "2018-01-01"
INTERVAL = "1d"
USE_DATA_CACHE = True

# --- Invariants inherited from TEMA-TEMPLATE_adjusted6_warmup.ipynb ---------
# Do not change these to "tidy up" the code: results are audited against them.
TRAIN_RATIO = 0.60
WARMUP_BARS = 220
INIT_CASH = 100_000
FEES = 0.0005
SLIPPAGE = 0.0005
FREQ = "1D"
MIN_TRADES_PER_YEAR = 2      # grid selection filter (see note below)
TOP_N_IS = 5                 # IS candidates carried into the OOS diagnostic
BATCH_SIZE = 1000
# YEAR_FREQ is per-ticker: 252D for equities, 365D for 24/7 crypto. It is
# auto-detected from bars/year (>330 -> crypto), exactly as in the template.

# --- Strategies -------------------------------------------------------------
# mode "grid"  -> full grid search on IS, top-5 carried to the OOS diagnostic
# mode "fixed" -> one canonical parameterisation, same IS/OOS treatment
#
# TEMA = Triple-EMA Crossover.
# Three ordinary EMAs.
# NOT Triple Exponential Moving Average.
#
# STRATEGY VERSIONING RULE -- see the README section of the same name.
# A published strategy definition is IMMUTABLE. When a methodology changes
# materially, the old definition keeps its key and the new one gets a NEW key;
# nothing is overwritten and nothing is removed from this registry. GridSearch
# and its dashboard are the complete research record. Boruta, downstream, is
# what decides which strategies survive selection.
#
# That is why 14 strategies are registered, including two Bollinger squeezes
# (BB_SQUEEZE_OG, BB_SQUEEZE) and two Schaff-style regimes (STC_REGIME,
# SCHAFF_STC). Redundancy is not a reason to delete one.
STRATEGIES = {
    "TEMA": {
        "enabled": True,
        "mode": "grid",
        "grid": {
            "ema1": list(range(4, 40, 3)),      # 12 values
            "ema2": list(range(80, 200, 3)),    # 40 values
            "ema3": list(range(100, 200, 3)),   # 34 values
        },
        # v1.4 keeps all three counts: the raw product, the structurally valid
        # population after TEMA_MIN_GAP, and what is actually evaluated.
        "expected_raw_combinations": 16320,
        "expected_gap_valid_combinations": 13944,
        "expected_combinations": 4880,          # evaluated = the 35% subsample
    },
    "EMA_DUAL": {
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast": [5, 10, 15, 20, 30, 40, 50, 60],
            "slow": [80, 100, 120, 150, 180, 200],
        },
    },
    "SMA_DUAL": {
        # slow=200 added in V1.1, which makes SMA_DUAL(50,200) mathematically
        # identical to the fixed GOLDEN_CROSS benchmark. GOLDEN_CROSS is kept.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast": [10, 20, 30, 40, 50, 60],
            "slow": [80, 100, 120, 150, 180, 200],
        },
        "expected_combinations": 36,     # every fast < every slow -> 6 x 6
    },
    "MACD": {
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast": [8, 12, 16],
            "slow": [20, 26, 35, 50],
            "signal": [5, 9, 12],
        },
    },
    "STC_REGIME": {
        # The project's own custom STC regime: optimised entry/exit levels
        # instead of a fixed midline. REGISTERED and researched in its own
        # right -- SCHAFF_STC does not replace it.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast_length": [12, 23, 34],
            "slow_length": [40, 50, 70],
            "cycle_length": [6, 10, 14],
            "entry_level": [20, 25],
            "exit_level": [75, 80],
        },
        "expected_combinations": 108,    # 3x3x3 valid fast<slow, x2 x2 levels
    },
    "SCHAFF_STC": {
        # Doug Schaff's original Trend Cycle. The three structural grids are
        # the same as STC_REGIME's; entry_level and exit_level are deliberately
        # absent -- the 50 midline is fixed methodology, not a parameter.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast_length": [12, 23, 34],
            "slow_length": [40, 50, 70],
            "cycle_length": [6, 10, 14],
        },
        "expected_combinations": 27,     # every fast < every slow -> 3 x 3 x 3
    },
    "BB_BOUNCE": {
        "enabled": True,
        "mode": "grid",
        "grid": {
            "period": [10, 20, 30, 40],
            "std": [1.5, 2.0, 2.5],
        },
    },
    "BB_SQUEEZE_OG": {
        # The ORIGINAL squeeze: sample sd, bottom quintile of a 126-bar
        # BandWidth distribution, squeeze required on the previous bar.
        # Frozen -- see the versioning rule above.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "period": [10, 20, 30, 40],
            "std": [1.5, 2.0, 2.5],
        },
        "expected_combinations": 12,     # no validity constraint -> 4 x 3
    },
    "BB_SQUEEZE": {
        # v1.4's redefined squeeze: population sd, 125-bar BandWidth low,
        # 5-bar recency. A NEW key, not an edit of BB_SQUEEZE_OG.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "period": [10, 20, 30, 40],
            "std": [1.5, 2.0, 2.5],
        },
        "expected_combinations": 12,     # no validity constraint -> 4 x 3
    },
    "GOLDEN_CROSS": {
        "enabled": True,
        "mode": "fixed",
        "params": {"fast": 50, "slow": 200},
        "sensitivity": {"fast": [40, 50, 60], "slow": [180, 200, 220]},
    },
    "SMA200_REGIME": {
        "enabled": True,
        "mode": "fixed",
        "params": {"period": 200},
        "sensitivity": {"period": [180, 200, 220]},
    },
    "DONCHIAN": {
        # V1.1: promoted from fixed to grid, using exactly the values its old
        # sensitivity block already declared. Sensitivity now comes from the
        # generic adjacent-grid rule, so the old fixed sensitivity block is gone.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "entry_period": [15, 20, 25],
            "exit_period": [5, 10, 15],
        },
        # exit_period < entry_period: 15->(5,10), 20->(5,10,15), 25->(5,10,15)
        "expected_combinations": 8,
    },
    "SUPERTREND": {
        # V1.1. Canonical TradingView Supertrend on Wilder ATR; entry/exit are
        # direction flips only, no extra price crossover and no filter.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "atr_period": [7, 10, 14, 20],
            "multiplier": [2.0, 3.0, 4.0],
        },
        "expected_combinations": 12,     # no validity constraint -> 4 x 3
    },
    "DOUBLE_KAMA": {
        # V1.1. Two TA-Lib KAMAs, fast/slow crossover. Deliberately bounded:
        # a Double-KAMA crossover, not a KAMA hyperparameter study.
        "enabled": True,
        "mode": "grid",
        "grid": {
            "fast": [5, 10, 15, 20],
            "slow": [30, 40, 50, 60],
        },
        "expected_combinations": 16,     # every fast < every slow -> 4 x 4
    },
}


# --- Paths ------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
FIGURES_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
