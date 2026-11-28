# Quantitative Research Pipeline

I refactored my trading research pipeline from Technotankers into a clean, reproducible version. This version follows QQQ from strategy research through ensemble selection to the TradingView export.

| Project | Question | Notebook |
| --- | --- | --- |
| 1. Strategy Research: Grid Search & Validation | Which strategy and parameters perform best on each asset, and do they hold up? | `01_strategy_research.ipynb` |
| 2. Ensemble Selection with Shadow Tests | Does combining strategies add something real, or is it chance? | `02_ensemble_selection.ipynb` |
| 3. Strategy Export to TradingView | How do we move a validated strategy to TradingView without translation errors? | `03_tradingview_export.ipynb` |

The research centres on **trend-following and momentum** strategies; the library also includes mean-reversion and volatility-breakout rules. The original research covered 67 assets.

## Project 1 in short

```
Price data → 60/40 time split → grid search on in-sample → top 5 by Sharpe
           → out-of-sample check of those 5 → sensitivity → in-sample-only hand-off
```

- **Demo settings:** the first notebook shows the QQQ configuration; methodology in `src/settings.py`. Fixed start date: 2018-01-01.
- **14 strategies** (moving-average crossovers, MACD, Schaff Trend Cycle, Bollinger Bands, Donchian, Supertrend, KAMA), long or flat, each with its own parameter grid.
- **Economic metrics** for every backtest: total and annual return, max drawdown, volatility, Sharpe, Sortino, trades, win rate, profit factor, expectancy.
- **Example strategy** (SMA200_REGIME, chosen for illustration after seeing out-of-sample results) compared with buy & hold, with equity and drawdown charts.
- **Costs and timing:** 0.05% fee + 0.05% slippage per trade; a signal at today's close trades at the next bar.
- **Safeguards:** a no-look-ahead test for every strategy, and a check that nothing out-of-sample reaches the next stage.
- **Fidelity:** the demo keeps the original QQQ signals and rankings. Both stages calculate profit factor as gross trading profit divided by the absolute gross trading loss.

## Project 2 in short

```
Project 1 hand-off → all OR (1–3 members) and AND (pairs) ensembles → rank by in-sample Sharpe
    → top 25 per logic → shadow test (50 random timings) → out-of-sample gates → leaderboard → sensitivity
```

- **12 trend-following strategies** combined (GOLDEN_CROSS and BB_BOUNCE are excluded from ensembles, as in the original research).
- **Shadow test:** for the top 25 per logic, the score is the percentage of 50 randomly timed trade schedules with a lower out-of-sample Sharpe. It gives context about timing; there is no qualifying shadow score.
- **Gates, not ranking:** out-of-sample checks reject weak ensembles; the in-sample Sharpe orders the survivors.
- **Fidelity:** the ensemble engine is copied from the original notebook and reproduces its QQQ results exactly.

## Project 3 in short

```
Project 2 winners (frozen) → render each member in Pine v6 → combine (OR / AND) → one-bar delay
    → parity check against Python → structural checks → pine/*.pine
```

- **Parity:** re-implementations of what the Pine code computes reproduce the Python member, combined and executed signals bar for bar.
- **Structural checks:** Pine v6, long only, a single one-bar delay, native order markers, no visual offsets.
- **Fidelity:** the exporter preserves the original QQQ signal formulas and includes only the Pine helpers used by each ensemble.

## Structure

```
01_strategy_research.ipynb   Project 1: grid search, validation, sensitivity, hand-off
02_ensemble_selection.ipynb  Project 2: ensembles, shadow test, gates, leaderboard, sensitivity
03_tradingview_export.ipynb  Project 3: Pine Script generation, parity and structural checks
src/
  settings.py                Methodology constants and the strategy registry
  strategies.py              Signal library: how each strategy creates entries and exits
  backtest.py                Engine: data, time split, backtest, metrics, sensitivity
  research.py                Runs one asset-strategy study from grid search to hand-off
  ensembles.py               Ensemble engine, shadow test, gates and sensitivity (original code)
  ensemble_tools.py          Presentation helpers for the ensemble notebook
  pine_export.py             Pine translator, signal parity and structural checks
  charts.py                  Chart style shared across the portfolio
data/                        Cached daily prices (QQQ) so results are reproducible
figures/                     Charts saved by the notebook
results/handoff_is_only.json Every strategy's in-sample best, passed to Project 2
results/ensemble_winners.json Leaderboard winners, passed to Project 3
pine/                        Generated TradingView scripts for QQQ (OR and AND winners)
```

## How to run

Tested with Python 3.12 on Windows (all three notebooks run end to end with the files in this repo).

```bash
python -m venv .venv
.venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab 01_strategy_research.ipynb
```

`TA-Lib` installs from prebuilt wheels on Windows, macOS and Linux with Python 3.12; if pip tries to compile it, install the TA-Lib C library first.

Run the notebooks in order from this folder. Project 1 takes about 1.5 minutes, mostly the 4,880 parameter sets of the TEMA strategy. Prices load from `data/`; delete a CSV to download it again from Yahoo Finance.

## Portfolio

The three projects are presented as case studies at [mateoormenocab.github.io/portfolio](https://mateoormenocab.github.io/portfolio/).

## Limitations

- Results are backtests with costs, not live trading. Out-of-sample results also reflect the market of those years.
- Testing many parameter sets and ensembles raises the chance that one looks good by luck; the shadow test addresses timing luck, not the number of tests.
- Project 2's out-of-sample gates use that window to accept or reject, so it is not fully untouched.
- `TEMA` here is a crossover of three ordinary moving averages, not the Triple Exponential Moving Average indicator. The name is kept from the original research.
