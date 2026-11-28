"""Chart helpers. One visual style across the portfolio: teal for the highlight, gray for the rest."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, StrMethodFormatter

ACCENT, GRAY, DARK, LIGHT = "#2A9D8F", "#B8BFC9", "#4B5563", "#E9EDF1"

plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
})


def plot_split(df, windows, ticker, path=None):
    """Price history with the warmup, in-sample and out-of-sample windows shaded."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(df.index, df["Close"], color=DARK, linewidth=1.2)
    train, train_eval, val = windows["train"], windows["train_eval"], windows["val"]
    ax.axvspan(train.index[0], train_eval.index[0], facecolor="none", edgecolor=GRAY, hatch="///",
               linewidth=0, label="Warmup (indicators only)")
    ax.axvspan(train_eval.index[0], train.index[-1], color=ACCENT, alpha=0.15, label="In-sample: choose")
    ax.axvspan(val.index[0], val.index[-1], color=DARK, alpha=0.10, label="Out-of-sample: check")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_title(f"{ticker}: parameters are chosen on the first 60% and checked on the last 40%")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _save(fig, path)


def plot_is_vs_oos(summary, path=None):
    """In-sample vs out-of-sample Sharpe of each in-sample winner."""
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for asset, marker in zip(summary["Asset"].unique(), ["o", "s"]):
        part = summary[summary["Asset"] == asset]
        ax.scatter(part["IS Sharpe"], part["OOS Sharpe"], s=46, marker=marker, color=ACCENT if marker == "o" else DARK,
                   alpha=0.85, label=asset)
    lo = min(summary["IS Sharpe"].min(), summary["OOS Sharpe"].min(), 0) - 0.1
    hi = max(summary["IS Sharpe"].max(), summary["OOS Sharpe"].max()) + 0.1
    ax.plot([lo, hi], [lo, hi], color=GRAY, linestyle=":", linewidth=1.5)
    ax.text(hi, hi, "  same in and out", color=DARK, fontsize=9, va="bottom", ha="right")
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Sharpe ratio, in-sample (where it was chosen)")
    ax.set_ylabel("Sharpe ratio, out-of-sample (new data)")
    ax.set_title("Each in-sample winner, scored again on new data")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, path)


def plot_top5(top5, title, path=None):
    """The five best in-sample candidates, side by side with their out-of-sample Sharpe."""
    labels = [c["label"] for c in top5]
    is_sh = [c["is_metrics"]["sharpe_ratio"] for c in top5]
    oos_sh = [c["oos_metrics"]["sharpe_ratio"] for c in top5]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(y - 0.2, is_sh, 0.38, color=GRAY, label="In-sample")
    ax.barh(y + 0.2, oos_sh, 0.38, color=ACCENT, label="Out-of-sample")
    ax.set_yticks(y, [f"#{i + 1}  {lab}" for i, lab in enumerate(labels)])
    ax.invert_yaxis()
    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.set_xlabel("Sharpe ratio")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    _save(fig, path)


def plot_sensitivity(sens, title, path=None):
    """Each one-step neighbour of the base parameters: in-sample and out-of-sample Sharpe."""
    base = sens["base_params"]
    rows = sens["variants"]
    labels = []
    for r in rows:
        changed = [k for k in base if r["params"][k] != base[k]]
        labels.append(", ".join(f"{k} {base[k]} → {r['params'][k]}" for k in changed))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.6))
    ax.barh(y - 0.2, [r["is_sharpe"] for r in rows], 0.38, color=GRAY, label="In-sample")
    ax.barh(y + 0.2, [r["oos_sharpe"] for r in rows], 0.38, color=ACCENT, label="Out-of-sample")
    ax.axvline(sens["base_is_sharpe"], color=GRAY, linestyle=":", linewidth=2, label="Base, in-sample")
    ax.axvline(sens["base_oos_sharpe"], color=ACCENT, linestyle=":", linewidth=2, label="Base, out-of-sample")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.set_xlabel("Sharpe ratio")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    _save(fig, path)


def plot_equity(bt, title, path=None, label="Strategy"):
    """Growth of 1 for the strategy and buy & hold, in-sample then out-of-sample, with drawdown."""
    fig, (ax, ax_dd) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    for window, start_value in (("is", 1.0), ("oos", None)):
        strat = (1 + bt[window].returns()).cumprod()
        hold = (1 + bt[f"{window}_buy_hold"].returns()).cumprod()
        if start_value is None:  # continue the OOS curves from where IS ended
            strat, hold = strat * last_strat, hold * last_hold
        last_strat, last_hold = strat.iloc[-1], hold.iloc[-1]
        ax.plot(hold.index, hold, color=GRAY, linewidth=1.3, label="Buy & hold" if window == "is" else None)
        ax.plot(strat.index, strat, color=ACCENT, linewidth=1.8, label=label if window == "is" else None)
        dd = strat / strat.cummax() - 1
        ax_dd.fill_between(dd.index, dd * 100, 0, color=ACCENT, alpha=0.45)
    split = bt["windows"]["val"].index[0]
    for a in (ax, ax_dd):
        a.axvline(split, color=DARK, linestyle=":", linewidth=1.2)
    ax.text(split, ax.get_ylim()[1], "  out-of-sample", color=DARK, fontsize=9, va="top")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}x"))
    ax.yaxis.set_minor_locator(LogLocator(subs=[2, 5]))
    ax.yaxis.set_minor_formatter(StrMethodFormatter("{x:g}x"))
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left")
    ax_dd.set_ylabel("Drawdown %")
    _save(fig, path)


def plot_strategy_board(board, asset, path=None):
    """Best in-sample Sharpe of every strategy on one asset, with its out-of-sample check."""
    part = board[board["Asset"] == asset].sort_values("IS Sharpe")
    y = np.arange(len(part))
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(part) + 1.4))
    ax.barh(y - 0.2, part["IS Sharpe"], 0.38, color=ACCENT, label="In-sample (selection)")
    ax.barh(y + 0.2, part["OOS Sharpe"], 0.38, color=GRAY, label="Out-of-sample (check)")
    ax.set_yticks(y, part["Strategy"])
    ax.axvline(0, color=DARK, linewidth=0.8)
    ax.set_xlabel("Sharpe ratio of each strategy's best in-sample parameters")
    ax.set_title(f"{asset}: best parameters of each strategy")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, path)


def plot_sensitivity_axes(sens, title, path=None):
    """In-sample and out-of-sample Sharpe as each parameter moves alone around the base."""
    base = sens["base_params"]
    axes_names = [k for k in base if any(v["params"][k] != base[k] for v in sens["variants"])]
    fig, axs = plt.subplots(1, len(axes_names), figsize=(3.2 * len(axes_names), 3.2), sharey=True, squeeze=False)
    for ax, name in zip(axs[0], axes_names):
        pts = sorted([(v["params"][name], v["is_sharpe"], v["oos_sharpe"]) for v in sens["variants"]
                      if all(v["params"][k] == base[k] for k in base if k != name)]
                     + [(base[name], sens["base_is_sharpe"], sens["base_oos_sharpe"])])
        x = [p[0] for p in pts]
        ax.plot(x, [p[1] for p in pts], color=ACCENT, marker="o", markersize=3, label="In-sample")
        ax.plot(x, [p[2] for p in pts], color=GRAY, marker="o", markersize=3, label="Out-of-sample")
        ax.axvline(base[name], color=DARK, linestyle=":", linewidth=1.2)
        ax.set_xlabel(name)
    axs[0][0].set_ylabel("Sharpe ratio")
    axs[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    _save(fig, path)


def plot_shadows(shadows, real, title, path=None):
    """Distribution of shadow Sharpe ratios against the real out-of-sample Sharpe."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    counts, _, _ = ax.hist(shadows, bins=12, color=GRAY, edgecolor="white", rwidth=0.9,
                           label="Shadows: same trades, random timing")
    ax.axvline(real, color=ACCENT, linewidth=2.5, label=f"Real ensemble: {real:.2f}")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_xlabel("Out-of-sample Sharpe ratio", labelpad=8)
    ax.set_ylabel("Number of shadows", labelpad=8)
    ax.set_title(title, pad=14)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    _save(fig, path)


def _save(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, bbox_inches="tight")
    plt.show()
