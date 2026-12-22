"""Compact map files: one record per field (2026), with the true crop and the model's answer at the end of May, June and July.
Each field is predicted by a model that never saw its 10 km block (and, in Brandenburg, never saw the state)."""
import sys, json, glob, os; sys.path.insert(0, "scripts")
import numpy as np, pyogrio, shapely
from shapely.geometry import box
from rasterio.features import rasterize
from rasterio.transform import from_origin
from pyproj import Transformer
from common import cls, CLASSES
name = sys.argv[1] if len(sys.argv) > 1 else "xgb"; MONTHS = ("May", "June", "July")
blocks = {b["id"]: b for b in json.load(open("data/proc/blocks.json"))}
files = sorted(glob.glob("data/proc/series/*_20??.npz")); sizes = [len(np.load(f)["c"]) for f in files]; start = np.r_[0, np.cumsum(sizes)]
P = {m: np.load(f"data/proc/prob_{name}_{m}.npy") for m in MONTHS}
nrw = sorted(i for i in blocks if i.startswith("nrw"))[::2]; keep = set(nrw) | {i for i in blocks if i.startswith("bb")}
LA, LO = 51.0, 10.0; out = []; mism = 0
for fi, f in enumerate(files):
    i, y = os.path.basename(f)[:-4].split("_")
    if y != "2026" or i not in keep: continue
    b = blocks[i]; bx = b["box"]; z = np.load(f)
    d = pyogrio.read_dataframe(f"data/proc/{b['state']}2026.gpkg", bbox=tuple(bx)); d["c"] = d.code.map(cls); d = d[d.c >= 0]
    d = d[d.within(box(*bx))].reset_index(drop=True); d["orig"] = d.geometry; d["geometry"] = d.buffer(-20); d = d[~d.is_empty].reset_index(drop=True)
    lab = rasterize(((g, k + 1) for k, g in enumerate(d.geometry)), out_shape=(500, 500), transform=from_origin(bx[0], bx[3], 20, 20), fill=0, dtype="int32")
    n = np.bincount(lab.ravel(), minlength=len(d) + 1)[1:]; lab[~np.isin(lab, np.nonzero(n >= 6)[0] + 1)] = 0
    e = d.iloc[np.unique(lab[lab > 0]) - 1]; p = e.representative_point()
    ok = np.allclose(np.c_[p.x, p.y], z["xy"], atol=1) and (e.c.to_numpy() == z["c"]).all(); mism += not ok
    if not ok: print("order mismatch", i); continue
    tr = Transformer.from_crs(b["epsg"], 4326, always_xy=True)
    for k, (g, c, ha) in enumerate(zip(e.orig, e.c, e.ha)):
        g = g.simplify(4); g = max(g.geoms, key=lambda q: q.area) if g.geom_type == "MultiPolygon" else g; rings = []
        for q in [g.exterior, *list(g.interiors)[:3]]:
            xx, yy = tr.transform(*np.array(q.coords)[:-1].T); v = np.c_[np.round((yy - LA) * 1e5), np.round((xx - LO) * 1e5)].astype(int)
            rings.append(np.r_[v[:1], np.diff(v, axis=0)].ravel().tolist())
        r = start[fi] + k; ans = []
        for m in MONTHS:
            o = np.argsort(-P[m][r])[:3]; ans += [[int(j), int(round(P[m][r][j] * 100))] for j in o]
        out.append([0 if i.startswith("nrw") else 1, int(c), round(float(ha), 1), ans, rings])
os.makedirs("docs/data", exist_ok=True); json.dump(out, open("docs/data/fields.json", "w"), separators=(",", ":"))
R = json.load(open(f"data/proc/report_{name}.json"))
meta = dict(classes=CLASSES, months=MONTHS, model=name, fields=len(out), nrw=sum(r[0] == 0 for r in out), bb=sum(r[0] == 1 for r in out),
            score={m: {t: [round(R[m][t]["acc"] * 100), round(R[m][t]["macro"] * 100)] for t in ("new places and year, NRW 2026", "Brandenburg 2026")} for m in MONTHS})
json.dump(meta, open("docs/data/meta.json", "w")); print(meta, "mismatches", mism, round(os.path.getsize("docs/data/fields.json") / 1e6, 1), "MB")
