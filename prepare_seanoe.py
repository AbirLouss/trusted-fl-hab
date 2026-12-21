"""Build the three French client files from the original SEANOE dataset (https://doi.org/10.17882/75706).

Download 76945.csv (environmental data) and 76948.csv (phytoplankton abundances) into data/, then run:
    python scripts/prepare_seanoe.py
"""
import os
import sys

import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "data"
KEYS = ["Station_Code", "Date", "Depth"]
env = pd.read_csv(os.path.join(D, "76945.csv"), comment="#")
ab = pd.read_csv(os.path.join(D, "76948.csv"), comment="#")
assert len(env) == len(ab) and (env[["Index"] + KEYS].values == ab[["Index"] + KEYS].values).all()
m = ab.merge(env.drop(columns=KEYS), on="Index")    # the two files describe the same samples, row by row
m["Date"] = pd.to_datetime(m["Date"])
for col, out in (("Alexandrium_minutum", "alexandrium_minutum.csv"),
                 ("Pseudonitzschia_australis", "pseudo_nitzschia_australis.csv"),
                 ("Pseudonitzschia_fraudulenta", "pseudo_nitzschia_fraudulenta.csv")):
    s = m.dropna(subset=[col])[KEYS + ["Salinity", "Temperature", "River_flow", "Turbidity", "Irradiance", col]]
    s.sort_values(["Date", "Station_Code"]).to_csv(os.path.join(D, out), index=False)
    print(f"{out}: {len(s)} records, {s.Station_Code.nunique()} stations, {s.Date.min():%Y}-{s.Date.max():%Y}")
