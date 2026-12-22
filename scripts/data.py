"""Turn the field series into regular 10-day steps (1 October to 30 September, 36 steps)."""
import json, glob, os, numpy as np
from datetime import date

STEPS = 36
END = {"March": 18, "April": 21, "May": 24, "June": 27, "July": 30, "August": 33, "September": 36}   # steps available at the end of the month


def grid(X, dates, y):
    """(fields, dates, bands) -> (fields, 36, bands), median of the clear dates in each step, nan when there is none."""
    s = np.array([min(((int(d[:4]) - (y - 1)) * 12 + int(d[5:7]) - 10) * 3 + min((int(d[8:]) - 1) // 10, 2), STEPS - 1) for d in dates])
    X = X.astype("float32"); X[X < 0] = np.nan; G = np.full((len(X), STEPS, X.shape[2]), np.nan, "float32")
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        for k in np.unique(s): G[:, k] = np.nanmedian(X[:, s == k], 1)
    return G / 1e4


def load():
    B = {b["id"]: b for b in json.load(open("data/proc/blocks.json"))}; out = []
    for f in sorted(glob.glob("data/proc/series/*_20??.npz")):
        i, y = os.path.basename(f)[:-4].split("_"); y = int(y); z = np.load(f); n = len(z["c"])
        out.append(dict(G=grid(z["X"], z["dates"], y), c=z["c"].astype(int), ha=z["ha"], code=z["code"], xy=z["xy"], block=np.full(n, i), year=np.full(n, y), fold=np.full(n, B[i]["fold"])))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def fill(G, upto):
    """Use only the first `upto` steps; gaps are filled forward and backward linearly inside that window."""
    G = G[:, :upto]; t = np.arange(upto); ok = ~np.isnan(G[..., 0]); F = np.zeros_like(G)
    for i in range(len(G)):
        k = np.nonzero(ok[i])[0]
        if len(k):
            for b in range(G.shape[2]): F[i, :, b] = np.interp(t, k, G[i, k, b])
    return F, ok


def features(F):
    """Bands plus indices per step."""
    B2, B3, B4, B5, B8, B11, B12 = np.moveaxis(F, 2, 0); e = 1e-4
    ix = [(B8 - B4) / (B8 + B4 + e), (B8 - B5) / (B8 + B5 + e), (B8 - B11) / (B8 + B11 + e), (B11 - B12) / (B11 + B12 + e), (B3 + B4) / (2 * B2 + e) / 3]   # last one: yellow rapeseed flowers
    return np.concatenate([F, np.stack(ix, 2)], 2).astype("float32")
