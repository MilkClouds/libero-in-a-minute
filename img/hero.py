"""Draws img/hero.png: (a) LIBERO success against GPU time for robotics training, (b) one record run over time.

uv run --with matplotlib python img/hero.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

CURVE = Path(__file__).resolve().parent.parent / "records/2026-12-10/loss-curve"
MIN, H, DAY, YEAR = 1 / 60, 1.0, 24.0, 8760.0
OURS_C, GREY, DARK, TEXT, MUTED, SHADE = "#a51c30", "#b8b8b8", "#5a5a5a", "#262626", "#6b6b6b", "#efefef"
# name, params label, GPU-hours of robotics training, LIBERO mean, parameters, label offset (points), alignment.
# Other policies: robot pretraining compute stated in each paper; their LIBERO fine-tuning is not included.
OTHERS = [
    ("OpenVLA", "7B", 21_500, 76.5, 7e9, (-34, -8), "right"),  # 64 A100 x 14 days
    ("SpatialVLA", "3.5B", 15_360, 78.1, 3.5e9, (-6, 40), "center"),  # 64 A100 x 10 days
    ("UniVLA", "7B", 960, 95.2, 7e9, (-30, 0), "right"),  # 32 A100 x 30 h; Prismatic-7B backbone
]
AREA = 1800 / 7e9  # marker area (pt^2) per parameter


def success_vs_time(ax):
    for name, size, hours, score, n, off, ha in OTHERS:
        ax.scatter(hours, score, s=n * AREA, color=GREY, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(
            f"{name} ({size})\n{score:.1f}%",
            (hours, score),
            xytext=off,
            textcoords="offset points",
            ha=ha,
            va="center",
            color=MUTED,
            fontsize=15,
            linespacing=1.25,
        )
    ours_h = 50 / 3600
    ax.scatter(ours_h, 95.2, s=60, color=OURS_C, zorder=4)
    ax.annotate(
        "Ours (23M)\n95.2%",
        (ours_h, 95.2),
        xytext=(12, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color=OURS_C,
        fontsize=16,
        fontweight="bold",
        linespacing=1.25,
    )
    ax.annotate(
        "",
        xy=(ours_h * 30, 98.6),
        xytext=(960 / 2.5, 98.6),
        arrowprops={"arrowstyle": "<->", "color": DARK, "lw": 1.4, "shrinkA": 0, "shrinkB": 0},
    )
    ax.text(
        (ours_h * 30 * 960 / 2.5) ** 0.5,
        99.4,
        ">10,000× less GPU time",
        ha="center",
        va="bottom",
        color=TEXT,
        fontsize=15,
    )
    ax.set_xscale("log")
    ax.set_xlim(4 / 3600, 8 * YEAR)
    ax.set_xticks([MIN, H, DAY, YEAR], ["1 min", "1 hour", "1 day", "1 year"])
    ax.minorticks_off()
    ax.set_ylim(70, 103)
    ax.set_yticks([70, 80, 90, 100])
    ax.set_xlabel("GPU time for robotics training (log)", color=TEXT, fontsize=16)
    ax.set_ylabel("LIBERO success (%)", color=TEXT, fontsize=16)
    ax.set_title("(a) Success vs. training compute", fontsize=17, fontweight="bold", color=TEXT, pad=12)
    ax.text(
        0.02,
        0.03,
        "circle area = parameter count",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=MUTED,
        fontsize=14,
    )
    ax.grid(True, axis="y", color=SHADE, lw=1, zorder=0)
    ax.set_axisbelow(True)


def loss_vs_time(ax):
    t = json.loads((CURVE / "timing.json").read_text())
    rows = {r["step"]: r for r in map(json.loads, (CURVE / "log.jsonl").read_text().splitlines())}
    train0 = t["startup_s"] + t["load_s"] + t["setup_s"]
    xs = [train0 + r["elapsed_s"] for r in rows.values()]
    ys = [r["loss"] for r in rows.values()]
    first = xs[0]  # first logged step (10); torch.compile runs before it
    spans = [(0, train0, "setup"), (train0, first, "compile")]
    for x0, x1, name in spans:
        ax.axvspan(x0, x1, color=SHADE, lw=0)
        ax.text(
            (x0 + x1) / 2,
            0.97,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            color=MUTED,
            fontsize=14,
            linespacing=1.2,
        )
    ax.axvline(train0, color="white", lw=2)
    ax.text(
        (first + t["total_s"]) / 2,
        0.97,
        "1,000 training steps",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        color=MUTED,
        fontsize=14,
    )
    ax.plot(xs, ys, color=OURS_C, lw=2.2, zorder=3)
    ax.axvline(t["total_s"], color=DARK, lw=1.2, ls="--")
    ax.annotate(
        f"checkpoint at {t['total_s']:.0f} s",
        (t["total_s"], ys[-1]),
        xytext=(-10, 40),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=TEXT,
        fontsize=15,
        arrowprops={"arrowstyle": "-", "color": DARK, "lw": 1},
    )
    ax.set_xlim(0, 53)
    ax.set_ylim(0, 1.25)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("wall-clock time on one H100 (s)", color=TEXT, fontsize=16)
    ax.set_ylabel("training loss", color=TEXT, fontsize=16)
    ax.set_title("(b) The record run, start to checkpoint", fontsize=17, fontweight="bold", color=TEXT, pad=12)


def main(out):
    for f in Path("/usr/share/fonts/truetype/liberation").glob("LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update(
        {
            "font.family": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 13,
            "axes.edgecolor": "#cccccc",
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.9), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
    success_vs_time(a)
    loss_vs_time(b)
    for ax in (a, b):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=3, color="#cccccc")
    fig.tight_layout(w_pad=4)
    fig.savefig(out, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "img/hero.png")
