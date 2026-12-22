"""How early is each crop known, how sure, and how well does it carry over. Ranges: 2.5-97.5 % over 1000 resamplings of whole blocks."""
import sys, json, os, glob; sys.path.insert(0, "scripts")
import numpy as np
END = {"March": 18, "April": 21, "May": 24, "June": 27, "July": 30, "August": 33, "September": 36}
from common import CLASSES
name = sys.argv[1] if len(sys.argv) > 1 else "xgb"; K = len(CLASSES)
D = {}
for f in sorted(glob.glob("data/proc/series/*_20??.npz")):
    z = np.load(f); n = len(z["c"]); i, y = os.path.basename(f)[:-4].split("_")
    for k, v in (("c", z["c"].astype(int)), ("block", np.full(n, i)), ("year", np.full(n, int(y)))): D.setdefault(k, []).append(v)
D = {k: np.concatenate(v) for k, v in D.items()}; c, b, y = D["c"], D["block"], D["year"]; nrw = np.char.startswith(b, "nrw")
TESTS = {"new places 2023-2025": nrw & (y < 2026), "new places and year, NRW 2026": nrw & (y == 2026), "Brandenburg 2026": ~nrw}
rng = np.random.default_rng(0)


def f1(M):
    tp = np.diagonal(M, 0, -2, -1); with_ = M.sum(-1) + M.sum(-2)
    return np.where(with_ > 0, 2 * tp / np.maximum(with_, 1), np.nan)


out = {}
for mo in END:
    p_f = f"data/proc/prob_{name}_{mo}.npy"
    if not os.path.exists(p_f): continue
    P = np.load(p_f); p = P.argmax(1); top = P.max(1); out[mo] = {}
    for tn, m in TESTS.items():
        bl, bi = np.unique(b[m], return_inverse=True); M = np.zeros((len(bl), K, K)); np.add.at(M, (bi, c[m], p[m]), 1)
        R = M[rng.integers(0, len(bl), (1000, len(bl)))].sum(1); F = f1(R); acc = np.trace(R, 0, 1, 2) / R.sum((1, 2))
        F0 = f1(M.sum(0)); sure = top[m] >= .9
        out[mo][tn] = dict(acc=float((p[m] == c[m]).mean()), acc_lo=float(np.percentile(acc, 2.5)), acc_hi=float(np.percentile(acc, 97.5)),
                           macro=float(np.nanmean(F0[:-1])), macro_lo=float(np.percentile(np.nanmean(F[:, :-1], 1), 2.5)), macro_hi=float(np.percentile(np.nanmean(F[:, :-1], 1), 97.5)),
                           f1=F0.round(3).tolist(), f1_lo=np.nanpercentile(F, 2.5, 0).round(3).tolist(), f1_hi=np.nanpercentile(F, 97.5, 0).round(3).tolist(), n=np.bincount(c[m], minlength=K).tolist(),
                           sure_share=float(sure.mean()), sure_acc=float((p[m][sure] == c[m][sure]).mean()) if sure.any() else None,
                           confusion=M.sum(0).astype(int).tolist())
json.dump(out, open(f"data/proc/report_{name}.json", "w"), indent=1)
print(name, "months:", list(out))
for tn in TESTS:
    print(f"\n{tn}\n{'month':<10}{'acc':>18}{'mean F1 (no other)':>24}{'share p>=.9':>13}{'its acc':>9}")
    for mo, r in out.items():
        r = r[tn]; print(f"{mo:<10}{r['acc']:.3f} [{r['acc_lo']:.3f}-{r['acc_hi']:.3f}]   {r['macro']:.3f} [{r['macro_lo']:.3f}-{r['macro_hi']:.3f}]   {r['sure_share']:.2f}  {r['sure_acc']:.3f}")
print("\nFirst month with F1 >= 0.80 (lower range bound >= 0.80 in brackets)")
for tn in TESTS:
    print(tn)
    for k in range(K - 1):
        a = next((mo for mo, r in out.items() if r[tn]["f1"][k] >= .8), "-"); s = next((mo for mo, r in out.items() if r[tn]["f1_lo"][k] >= .8), "-")
        print(f"  {CLASSES[k]:<20} {a:<10} ({s})  n={out[list(out)[-1]][tn]['n'][k]}")
