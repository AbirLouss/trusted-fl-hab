"""Error metrics, simple reference forecasts and bloom-event detection."""
import numpy as np

from .model import predict


def errors(c, p):
    """RMSE (scaled units) and MASE (scale = mean one-step change in the training period)."""
    e = np.asarray(p, float) - c.yte.numpy()
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MASE=float(np.mean(np.abs(e)) / c.naive))


def persistence(c, part="te"):
    """Repeats the last observed value."""
    return getattr(c, "X" + part)[:, -1, -1].numpy()


def climatology(c, part="te", days=15):
    """Mean of the training targets within +-days of the same day of year."""
    doy = c.dates.dayofyear.values
    tr = c.tau[c.tau < c.split[0]]
    sel = {"va": (c.tau >= c.split[0]) & (c.tau < c.split[1]), "te": c.tau >= c.split[1]}[part]
    t, Y = c.tau[sel], c.ytr.numpy()
    d = np.abs(doy[t][:, None] - doy[tr][None])
    w = np.minimum(d, 365 - d) <= days
    m = w.sum(1)
    return np.where(m > 0, (w * Y[None]).sum(1) / np.maximum(m, 1), Y.mean())


def score(c, p, level, cut=None):
    """Precision, recall and F1 for observed values >= level; an alarm is raised when the forecast >= cut."""
    o = c.units(c.yte.numpy()) >= level * (1 - 1e-4)
    f = c.units(p) >= (level if cut is None else cut) * (1 - 1e-4)
    tp, fp, fn = int((o & f).sum()), int((~o & f).sum()), int((o & ~f).sum())
    return dict(events=int(o.sum()), TP=tp, FP=fp, FN=fn,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                F1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan)


def tuned_cut(c, pv, level):
    """Alarm cut-off that maximises F1 on the validation period (never on the test period)."""
    o = c.units(c.yva.numpy()) >= level * (1 - 1e-4)
    q = c.units(pv)
    if o.sum() < 3:
        return None
    best = max((2 * (o & (q >= t)).sum() / ((q >= t).sum() + o.sum()), t)
               for t in np.unique(np.quantile(q, np.linspace(0.02, 0.995, 80))))
    return float(best[1])


def evaluate(model, seed, clients, test_preds, val_preds):
    """Rows of errors and bloom-detection scores for one model and one run."""
    err, ev = [], []
    for c, p, pv in zip(clients, test_preds, val_preds):
        err.append(dict(model=model, seed=seed, client=c.name, **errors(c, p)))
        for which, L in zip(("alert", "lower"), c.levels):
            cut = tuned_cut(c, pv, L) if pv is not None else None
            if pv is None or cut is not None:
                ev.append(dict(model=model, seed=seed, client=c.name, level=L, which=which, **score(c, p, L, cut)))
    return err, ev


def nets_preds(nets, clients):
    return [predict(n, c.Xte) for n, c in zip(nets, clients)], [predict(n, c.Xva) for n, c in zip(nets, clients)]
