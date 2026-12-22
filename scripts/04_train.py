"""Compare models at each cut-off month. Tests: unseen blocks, unseen year (NRW 2026), unseen state (Brandenburg 2026).
Fold k of the NRW blocks is never in training when it is tested, so year and state tests are also on unseen places."""
import sys, json, time; sys.path.insert(0, "scripts")
import numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from data import *; from common import CLASSES
K = len(CLASSES); D = load(); c, y, f, st = D["c"], D["year"], D["fold"], np.char.startswith(D["block"], "nrw")
print({k: (int(((y == k) & st).sum()), int(((y == k) & ~st).sum())) for k in np.unique(y)}, flush=True)
rng = np.random.default_rng(1)


def take(m, cap=5000):
    """At most `cap` fields per class for training, so grassland does not swamp the rest."""
    return np.concatenate([rng.permutation(i)[:cap] for k in range(K) if len(i := np.nonzero(m & (c == k))[0])])


def fit(name, X, t):
    w = np.bincount(t, minlength=K); w = (len(t) / K / np.maximum(w, 1))[t] ** .5
    if name == "rf": return RandomForestClassifier(400, min_samples_leaf=2, max_features="sqrt", n_jobs=4, random_state=0).fit(X, t, w).predict_proba
    import xgboost as xgb; m = xgb.XGBClassifier(n_estimators=450, max_depth=7, learning_rate=.08, subsample=.8, colsample_bytree=.3, tree_method="hist", n_jobs=4, random_state=0).fit(X, t, sample_weight=w)
    return m.predict_proba


if __name__ == "__main__":
    months = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else list(END); models = (sys.argv[2] if len(sys.argv) > 2 else "rf,xgb").split(","); res = {}
    for mo in months:
        X = features(fill(D["G"], END[mo])[0]); X = X.reshape(len(X), -1)
        for name in models:
            t0 = time.time(); P = np.zeros((len(c), K), "float32"); nb = np.zeros(len(c))
            for k in range(4):
                i = take(st & (y < 2026) & (f != k)); pr = fit(name, X[i], c[i])
                te = (st & (f == k)) | ~st; P[te] += pr(X[te]); nb[te] += 1
            P /= nb[:, None]; np.save(f"data/proc/prob_{name}_{mo}.npy", P); p = P.argmax(1); r = {}
            for tn, m in (("new places 2023-2025", st & (y < 2026)), ("new places and year, NRW 2026", st & (y == 2026)), ("Brandenburg 2026", ~st)):
                F = f1_score(c[m], p[m], labels=range(K), average=None); r[tn] = dict(acc=float((p[m] == c[m]).mean()), macro=float(F[:-1].mean()), f1=[round(float(v), 3) for v in F])
            res[f"{mo}|{name}"] = r; print(mo, name, *(f"{t}: acc {v['acc']:.3f} F1 {v['macro']:.3f};" for t, v in r.items()), f"{time.time()-t0:.0f} s", flush=True)
            json.dump(r, open(f"data/proc/res_{name}_{mo}.json", "w"))
