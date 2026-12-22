"""One small time network for all cut-off months: training randomly hides everything after a random step."""
import sys, json, time, importlib; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import f1_score
T = importlib.import_module("04_train"); from data import *
torch.manual_seed(0); torch.set_num_threads(4); c, y, f, st, K = T.c, T.y, T.f, T.st, T.K
G = T.D["G"]; ok = ~np.isnan(G[..., 0]); mu, sd = np.nanmean(G[st], (0, 1)), np.nanstd(G[st], (0, 1))
V = np.where(ok[..., None], (G - mu) / sd, 0).astype("float32"); V = torch.tensor(np.concatenate([V, ok[..., None]], 2)); C = torch.tensor(c)


class Net(nn.Module):
    def __init__(s, d=96):
        super().__init__(); s.a = nn.Linear(V.shape[2], d); s.p = nn.Parameter(torch.randn(1, STEPS, d) * .02)
        s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 192, .2, batch_first=True, norm_first=True), 2); s.o = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, K))
    def forward(s, x, upto):
        """upto: number of steps that may be seen, one per sample; steps without a clear image are ignored too."""
        see = (torch.arange(STEPS)[None] < upto[:, None]) & (x[..., -1] > 0); see[:, 0] |= ~see.any(1)
        h = s.t(s.a(x) + s.p, src_key_padding_mask=~see); w = see[..., None].float()
        return s.o(torch.cat([(h * w).sum(1) / w.sum(1), h.masked_fill(w == 0, -9).amax(1)], 1))


def train(i, epochs=15, bs=512):
    m = Net(); op = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.02); n = len(i); sch = torch.optim.lr_scheduler.OneCycleLR(op, 2e-3, total_steps=epochs * (n // bs + 1))
    w = np.bincount(c[i], minlength=K); w = torch.tensor((n / K / w) ** .5, dtype=torch.float32); L = nn.CrossEntropyLoss(w, label_smoothing=.05); g = torch.Generator().manual_seed(0)
    for e in range(epochs):
        for q in torch.randperm(n, generator=g).split(bs):
            j = torch.tensor(i)[q]; x = V[j].clone(); x[..., :-1] += torch.randn_like(x[..., :-1]) * .03; x[..., :-1] += torch.randn(len(j), 1, x.shape[2] - 1) * .05
            x[..., -1] *= (torch.rand(len(j), STEPS) > .15)           # drop some dates, as clouds would
            op.zero_grad(); L(m(x, torch.randint(12, STEPS + 1, (len(j),))), C[j]).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1); op.step(); sch.step()
    return m.eval()


P = {mo: np.zeros((len(c), K), "float32") for mo in END}; nb = np.zeros(len(c))
for k in range(4):
    t0 = time.time(); m = train(T.take(st & (y < 2026) & (f != k), 4000)); te = np.nonzero((st & (f == k)) | ~st)[0]; nb[te] += 1; torch.save(m.state_dict(), f"data/proc/net_{k}.pt")
    with torch.no_grad():
        for mo, u in END.items():
            for q in np.array_split(te, max(1, len(te) // 4000)): P[mo][q] += m(V[q], torch.full((len(q),), u)).softmax(1).numpy()
    print("fold", k, f"{time.time()-t0:.0f} s", flush=True)
np.savez("data/proc/net_scale.npz", mu=mu, sd=sd)
for mo in END:
    p = P[mo] / nb[:, None]; np.save(f"data/proc/prob_net_{mo}.npy", p); q = p.argmax(1); r = {}
    for tn, s in (("new places 2023-2025", st & (y < 2026)), ("new places and year, NRW 2026", st & (y == 2026)), ("Brandenburg 2026", ~st)):
        F = f1_score(c[s], q[s], labels=range(K), average=None); r[tn] = dict(acc=float((q[s] == c[s]).mean()), macro=float(F[:-1].mean()), f1=[round(float(v), 3) for v in F])
    json.dump(r, open(f"data/proc/res_net_{mo}.json", "w")); print(mo, "net", *(f"{t}: acc {v['acc']:.3f} F1 {v['macro']:.3f};" for t, v in r.items()), flush=True)
