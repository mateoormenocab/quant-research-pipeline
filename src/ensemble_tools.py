"""Presentation helpers for the ensemble notebook. They reuse the original engine in
ensembles.py and add nothing to the methodology."""
import numpy as np
import vectorbt as vbt

from . import ensembles as E
from .settings import FEES, FREQ, INIT_CASH, SLIPPAGE


def member_index(ctx, row):
    """Positions of a leaderboard row's members inside the prepared ticker context."""
    names = [m["strategy"] for m in row["members"]]
    return tuple(i for i, m in enumerate(ctx["members"]) if m["strategy"] in names)


def ensemble_backtests(ctx, idx, logic):
    """IS and OOS portfolios of one ensemble, next to buy & hold on the same windows."""
    out = {"windows": ctx["w"]}
    for window in ("is", "oos"):
        out[window] = E._portfolio_for(ctx, idx, window, logic)
        close = ctx["windows"][window][1]["Close"]
        out[f"{window}_buy_hold"] = vbt.Portfolio.from_holding(close, init_cash=INIT_CASH, fees=FEES,
                                                               slippage=SLIPPAGE, freq=FREQ)
    return out


def shadow_sharpes(ctx, idx, logic, seed=E.RANDOM_SEED):
    """The 50 shadow Sharpe ratios of the FIRST ensemble tested in a (ticker, logic) run.

    The original test draws from one fresh default_rng(seed) per (ticker, logic), so the
    first ensemble's shadows are the first 50 permutations of that generator.
    """
    rng = np.random.default_rng(seed)
    entries, exits = E.ensemble_signals(ctx, idx, "oos", logic)
    close = ctx["windows"]["oos"][1]["Close"]
    pos = E.position_schedule(entries, exits)
    values = []
    for _ in range(E.BORUTA_SHUFFLES):
        s_entries, s_exits = E.signals_from_schedule(E.shadow_schedule(pos, rng), close.index)
        values.append(E.sharpe(E.ensemble_portfolio(s_entries, s_exits, close).returns(), ctx["ann"]))
    return np.asarray(values)
