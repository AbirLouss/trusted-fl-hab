"""Loading and preprocessing of one client's records."""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.impute import KNNImputer

from .config import CLIENTS, WINDOW


class Client:
    """Daily series of one client, split in time into training (72%), validation (8%) and test (20%) periods.

    - values below the detection limit ("<x") are set to x / 2
    - one value per sampling date: median of the inputs, highest value of the target over all stations
    - missing inputs are filled with KNN imputation fitted on the training period
    - Min-Max scaling fitted on the training period
    - each sample uses the previous WINDOW sampling dates to predict the next one
    """

    def __init__(self, name, folder="data", agg="max"):
        f, tgt, feats, log, self.levels = CLIENTS[name]
        self.name, self.log = name, log
        p = os.path.join(folder, f)
        df = pd.read_csv(p) if p.endswith(".csv") else pd.read_excel(p)
        df["Date"] = pd.to_datetime(df["Date"])
        y = df[tgt].astype(str).str.strip()
        cens = y.str.startswith("<")
        y = pd.to_numeric(y.where(~cens, y.str.replace("<", "").str.strip()), errors="coerce")
        y[cens] /= 2
        df[tgt] = y
        df = df.dropna(subset=[tgt])
        if log:
            df[tgt] = np.log1p(df[tgt].clip(lower=0))
        g = df.groupby("Date")
        daily = g[feats].median().assign(**{tgt: g[tgt].agg(agg)}).sort_index()
        self.dates = daily.index
        arr = daily.to_numpy(np.float64)
        n = len(arr)
        self.n_rows, self.d = n, arr.shape[1]
        a = int(0.8 * (n - 1))
        v0 = int(0.9 * a)
        if np.isnan(arr).any():
            arr = KNNImputer(n_neighbors=5).fit(arr[:v0]).transform(arr)
        mn, mx = arr[:v0].min(0), arr[:v0].max(0)
        s = (arr - mn) / (mx - mn + 1e-8)
        self.y_min, self.y_rng = float(mn[-1]), float(mx[-1] - mn[-1] + 1e-8)
        o = np.arange(WINDOW - 1, n - 1)
        tau = o + 1
        idx = o[:, None] + np.arange(-WINDOW + 1, 1)[None]
        X = torch.as_tensor(s[idx], dtype=torch.float32)
        Y = torch.as_tensor(s[tau, -1], dtype=torch.float32)
        for k, m in (("tr", tau < v0), ("va", (tau >= v0) & (tau < a)), ("te", tau >= a)):
            m = torch.as_tensor(m)
            setattr(self, "X" + k, X[m])
            setattr(self, "y" + k, Y[m])
        self.tau, self.split = tau, (v0, a)
        self.naive = float(np.abs(np.diff(self.ytr.numpy())).mean() + 1e-8)   # MASE scale, training period

    def units(self, y):
        """Scaled values back to cells/L or ug/L."""
        z = np.asarray(y) * self.y_rng + self.y_min
        return np.expm1(z) if self.log else z

    def without_history(self):
        """Inputs without past bloom values (environment-driven baseline)."""
        for k in ("Xtr", "Xva", "Xte"):
            setattr(self, k, getattr(self, k)[:, :, :-1])
        self.d -= 1
        return self


def load_all(folder="data", agg="max"):
    return [Client(n, folder, agg) for n in CLIENTS]
