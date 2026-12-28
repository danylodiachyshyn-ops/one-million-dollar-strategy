"""Patterns, step 3: Matrix Profile motifs, found each month on earlier sessions only.   python tested/patterns_3_matrix_profile.py

No returns after the entry are read here. Settings: notes/step-16-patterns.md
Writes results/patterns/motifs.parquet (catalogue per month) and assignments.parquet (one row per session and configuration).
Distances are the ones of a matrix profile, kept up to date session by session, so 59 monthly refits cost one pass. Checked against stumpy in the tests.
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")      # one thread per process, the processes run side by side
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from itertools import product  # noqa: E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results/patterns"
CHANNELS, LENGTHS, VERSIONS = ("ret", "cum", "vol", "press", "rv"), (5, 10, 15, 30), ("shape", "level")
CONFIGS = list(product(CHANNELS, LENGTHS, VERSIONS))
FIRST, K, MATCH = "2022-01", 5, 0.2                       # first evaluation month, motifs per month, squared radius per minute


def wide(panel, channel):
    """Sessions x 30 minutes."""
    return panel.pivot(index="date", columns="minute", values=channel)


def windows(x, channel, length, version, scale_rows):
    """Sessions x positions x length, standardised. scale_rows: sessions that may set the scale of the level version."""
    w = np.lib.stride_tricks.sliding_window_view(x, length, axis=1).astype(float)
    if channel == "cum":
        w = w - np.concatenate([np.zeros((len(x), 1)), x[:, :x.shape[1] - length]], axis=1)[:, :, None]     # move since the window opened
    if version == "shape":
        spread = w.std(axis=2, keepdims=True)
        return np.where(spread > 1e-12, (w - w.mean(axis=2, keepdims=True)) / np.where(spread > 1e-12, spread, 1), 0).astype("float32")
    past = w[scale_rows]
    return ((w - (past.mean() if channel == "vol" else 0)) / past.std()).astype("float32")


def sq_dist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0)


def pick(flat, counts, r2):
    """Most matched window first; the next ones must be more than two radii from those already chosen."""
    free, chosen = np.ones(len(flat), bool), []
    while len(chosen) < K and free.any():
        best = int(np.argmax(np.where(free, counts, -1)))
        chosen.append(best)
        free &= sq_dist(flat[best:best + 1], flat)[0] > 4 * r2
    return chosen


def walk(z, months=None):
    """Go through the sessions once. months: evaluation month of each session or None. Returns matches per window, novelty, catalogues, assignments."""
    n, p, m = z.shape
    r2, flat = MATCH * m, z.reshape(n * p, m)
    counts, novelty, books, rows = np.zeros(n * p, int), np.full(n, np.nan), {}, []
    for s in range(n):
        month = months[s] if months is not None else None
        if month and month not in books:                  # first session of the month: only earlier sessions are in counts
            books[month] = [(i, counts[i]) for i in pick(flat[:s * p], counts[:s * p], r2)]
        if s:
            d = sq_dist(z[s], flat[:s * p])
            hit = d <= r2
            counts[:s * p] += hit.any(axis=0)
            counts[s * p:(s + 1) * p] = hit.reshape(p, s, p).any(axis=2).sum(axis=1)
            novelty[s] = np.sqrt(d.min(axis=1).max() / r2)
        if month:
            d = sq_dist(z[s], flat[[i for i, _ in books[month]]])
            pos, slot = np.unravel_index(d.argmin(), d.shape)
            rows.append((s, month, slot, pos, np.sqrt(d.min() / r2)))
    return counts, novelty, books, rows


def name_motifs(books, flat, r2):
    """A motif keeps the name of last month's motif if it is within one radius of it."""
    names, last, new = {}, {}, 0
    for month, book in books.items():
        now = {}
        for slot, (i, _) in enumerate(book):
            old = {n: sq_dist(flat[i:i + 1], flat[j:j + 1])[0, 0] for n, j in last.items() if n not in now}
            near = min(old, key=old.get) if old else None
            if near is None or old[near] > r2:
                new += 1
                near = f"M{new}"
            now[near] = i
            names[month, slot] = near
        last = now
    return names


def run(config):
    channel, length, version = config
    x = wide(pd.read_parquet(OUT / "panel.parquet", columns=["date", "minute", channel]), channel)
    z = windows(x.values, channel, length, version, x.index < FIRST)
    _, novelty, books, rows = walk(z, [d[:7] if d >= FIRST else None for d in x.index])
    names = name_motifs(books, z.reshape(-1, length), MATCH * length)
    p, key = z.shape[1], dict(channel=channel, length=length, version=version)
    cat = pd.DataFrame([dict(**key, month=mo, slot=s, name=names[mo, s], sessions=c, example=x.index[i // p], minute=i % p)
                        for mo, book in books.items() for s, (i, c) in enumerate(book)])
    a = pd.DataFrame([dict(**key, date=x.index[s], motif=names[mo, slot], minute=pos, distance=dist, novelty=novelty[s]) for s, mo, slot, pos, dist in rows])
    return cat, a


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(run, sorted(CONFIGS, key=lambda c: c[1])))
    cat, a = (pd.concat(p, ignore_index=True) for p in zip(*parts))
    cat.to_parquet(OUT / "motifs.parquet", index=False)
    a.to_parquet(OUT / "assignments.parquet", index=False)
    key = ["channel", "length", "version"]
    end = cat[cat.month == cat.month.max()]
    table = end.groupby(key).agg(top_motif_sessions=("sessions", "max"), fifth_motif_sessions=("sessions", "min"))
    table["names_ever"] = cat.groupby(key).name.nunique()
    table["matched_after"] = a.assign(ok=a.distance <= 1).groupby(key).ok.mean()
    print(f"Catalogues for {cat.month.nunique()} months, {a.date.nunique()} sessions assigned. Last catalogue: sessions containing the motif, out of about 2,470")
    print(table.round(2).to_string())
