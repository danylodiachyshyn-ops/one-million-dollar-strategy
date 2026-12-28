"""Free price history before our own data, saved to data/history/ (not in git).   pip install histdata pyarrow; python working/fetch_history.py

  spx_1m.parquet   S&P 500 CFD, one-minute bid bars 2011-2026 from histdata.com, clock: see file_clock in tested/experiment_history.py
  VIXCLS.csv, VXVCLS.csv   daily closes of VIX and VIX3M from FRED. The close is after our 15:56 entry: use the previous day's only.
Checks against our own data: notes/step-13-free-history.md
"""
from pathlib import Path
import sys
import tempfile
import time
import urllib.request
import zipfile
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data/history"


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        bars = pd.read_csv(z.open(name), sep=";", header=None, usecols=range(5), names=["time", "open", "high", "low", "close"])
    bars["time"] = pd.to_datetime(bars.time, format="%Y%m%d %H%M%S")
    return bars


def build(folder):
    bars = pd.concat(read_zip(p) for p in sorted(Path(folder).glob("*SPXUSD*.zip")))
    bars = bars.drop_duplicates("time").sort_values("time")
    assert set(range(2011, 2027)) <= set(bars.time.dt.year), "a year is missing"
    OUT.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(OUT / "spx_1m.parquet", index=False)
    print(len(bars), "bars", bars.time.iloc[0], "to", bars.time.iloc[-1])


if __name__ == "__main__":
    if len(sys.argv) > 1:                      # folder with zips that are already downloaded
        build(sys.argv[1])
    else:
        from histdata import download_hist_data
        with tempfile.TemporaryDirectory() as tmp:
            for year in range(2011, 2026):
                download_hist_data(year=str(year), month=None, pair="spxusd", output_directory=tmp, verbose=False)
                time.sleep(5)                  # free service: one file at a time
            for month in range(1, 13):         # the current year comes month by month
                try:
                    download_hist_data(year="2026", month=str(month), pair="spxusd", output_directory=tmp, verbose=False)
                except AssertionError:         # "no token": this month is not published yet
                    break
                time.sleep(5)
            build(tmp)
    for s in ("VIXCLS", "VXVCLS"):
        urllib.request.urlretrieve(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2011-01-01", OUT / f"{s}.csv")
