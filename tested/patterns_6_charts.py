"""Patterns, step 6: what the motifs look like, and the most unusual sessions.   python tested/patterns_6_charts.py

Writes results/patterns/motifs.png (last catalogue of the configurations that passed gate 1) and discords.csv
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patterns_4_gate1 import KEY, mp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, GRAY, INK, MUTED, SURFACE = "#257de0", "#c9c9c9", "#191919", "#666666", "#ffffff"
TITLES = {"press": "Pressure", "vol": "Volume"}

if __name__ == "__main__":
    a = pd.read_parquet(mp.OUT / "assignments.parquet")
    top = a.sort_values("novelty", ascending=False).groupby(KEY).head(5)[KEY + ["date", "novelty"]].sort_values(KEY + ["novelty"], ascending=[True] * 3 + [False])
    top.to_csv(mp.OUT / "discords.csv", index=False)
    print("Most unusual sessions since 2022, 10-minute level windows (distance to the nearest earlier window, in match radii)")
    for c, g in top[(top.length == 10) & (top.version == "level")].groupby("channel"):
        print(f"  {c}: " + ", ".join(f"{d} ({n:.1f})" for d, n in zip(g.date, g.novelty)))

    gate1, cat = pd.read_csv(mp.OUT / "gate1.csv"), pd.read_parquet(mp.OUT / "motifs.parquet")
    good = gate1[gate1.passes]
    if good.empty:
        sys.exit("No configuration passed gate 1: no motif chart.")
    fig, axes = plt.subplots(len(good), mp.K, figsize=(12, 2.9 * len(good) + 0.8), sharex="row", sharey=True, squeeze=False, facecolor=SURFACE)
    for row, c in zip(axes, good.itertuples()):
        x = mp.wide(pd.read_parquet(mp.OUT / "panel.parquet", columns=["date", "minute", c.channel]), c.channel)
        z = mp.windows(x.values, c.channel, c.length, c.version, x.index < mp.FIRST)
        flat = z.reshape(-1, c.length)
        book = cat[(cat.channel == c.channel) & (cat.length == c.length) & (cat.version == c.version) & (cat.month == cat.month.max())]
        for ax, m in zip(row, book.itertuples()):
            members = flat[mp.sq_dist(z[x.index.get_loc(m.example), m.minute][None], flat)[0] <= mp.MATCH * c.length]
            minutes = np.arange(1, c.length + 1)
            ax.plot(minutes, members[np.random.default_rng(0).choice(len(members), min(25, len(members)), replace=False)].T, color=GRAY, lw=0.7)
            ax.plot(minutes, members.mean(axis=0), color=BLUE, lw=2)
            ax.set_title(f"{TITLES.get(c.channel, c.channel)} {m.name}\nin {m.sessions:,} of {(x.index < m.month).sum():,} sessions", fontsize=9, color=INK, loc="left")
            ax.set_facecolor(SURFACE)
            ax.axhline(0, color=GRAY, lw=0.6)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRAY)
            ax.tick_params(colors=MUTED, labelsize=8, length=0)
            ax.set_xticks(minutes)
        row[0].set_ylabel("standard deviations\nwithin the window", fontsize=8, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("minute of the window", fontsize=8, color=MUTED)
    fig.suptitle("Motifs that repeat more than chance: blue = average, gray = 25 sample matches", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(mp.OUT / "motifs.png", dpi=130, facecolor=SURFACE)
    print("Saved", mp.OUT / "motifs.png")
