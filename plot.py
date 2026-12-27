"""Generate the domain-mix sensitivity figure without reading prediction text."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from metrics import load, mixture


def main():
    rows = load()
    share = sum(r.n for r in rows if r.domain == "direction") / sum(r.n for r in rows)
    curves = list(zip(*(mixture(rows, i/100) for i in range(101))))
    fig, ax = plt.subplots(figsize=(11.2, 5.05), layout="constrained")
    ax.set(xlim=(-1, 103), ylim=(46, 102))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel("Share of stock direction examples", labelpad=10)
    ax.set_ylabel("Expected accuracy", labelpad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dae2ea")
    ax.tick_params(length=0, pad=8, colors="#33465b")
    ax.axvline(100*share, color="#60768a", zorder=1, linestyle="--", linewidth=1.3)
    ax.text(100*share, 93, f"Observed mix\n{share:.1%}", color="#33465b",
            ha="center", bbox=dict(facecolor="white", edgecolor="none"))
    colors = ["#627587", "#315ec3", "#007766"]
    for i, (curve, label) in enumerate(zip(curves, ["Zero-shot", "Label SFT", "Rationale SFT"])):
        ax.plot(range(101), curve, linewidth=2.8, label=label, color=colors[i])
        ax.scatter(share*100, float(mixture(rows, share)[i]), color=colors[i],
                   edgecolor="white", s=75, zorder=4)
    ax.legend(loc="lower left", frameon=False, ncol=3, handlelength=2)
    ax.set_title("FinMini   /   How task mix affects accuracy", loc="left",
                 color="#142f45", fontsize=16, weight="bold", pad=18)
    fig.savefig(Path(__file__).with_name("task-mix.png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
