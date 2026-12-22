"""Median reflectance per field and date (inner part of the field only). One file per block and season; can be stopped and started again."""
import sys, json, time, traceback; sys.path.insert(0, "scripts")
from s2 import *
from s2 import _read
from common import *
import geopandas as gpd, pandas as pd, pyogrio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from shapely.geometry import box, shape, mapping

blocks = json.load(open("data/proc/blocks.json"))
part, parts = int(sys.argv[1]), int(sys.argv[2]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else 9999
jobs = [(b, y) for y in (2025, 2026, 2024, 2023) for b in blocks if b["state"] == "nrw" or y == 2026]
jobs = jobs[part::parts]; done = 0


def fields(b, y):
    bx = b["box"]
    d = pyogrio.read_dataframe(f"data/proc/{b['state']}{y}.gpkg", bbox=tuple(bx)); d["c"] = d.code.map(cls); d = d[d.c >= 0]
    d = d[d.within(box(*bx))].reset_index(drop=True); d["geometry"] = d.buffer(-20)
    d = d[~d.is_empty].reset_index(drop=True)
    lab = rasterize(((g, i + 1) for i, g in enumerate(d.geometry)), out_shape=(500, 500), transform=from_origin(bx[0], bx[3], 20, 20), fill=0, dtype="int32")
    n = np.bincount(lab.ravel(), minlength=len(d) + 1)[1:]
    lab[~np.isin(lab, np.nonzero(n >= 6)[0] + 1)] = 0
    return d, lab, n


def work(b, y, pool, outer):
    out = f"data/proc/series/{b['id']}_{y}.npz"
    if os.path.exists(out): return None
    t = time.time(); d, lab, n = fields(b, y); idx = np.nonzero(lab.ravel())[0]; key = lab.ravel()[idx] - 1; use = np.unique(key)
    S = scenes(b["tile"], f"{y-1}-10-01", f"{y}-09-30", 65, center[b["tile"]])
    g0 = geo(b["epsg"], b["box"]); S = {k: v for k, v in S.items() if shape(v.geometry).buffer(0).intersection(g0).area > .3 * g0.area}   # orbits that miss the block
    pc.sign(next(iter(S.values())).assets["SCL"].href)      # get the access token once, before many threads ask for it
    def one(kv):
        r = read_scene(kv[1], b["box"], pool)
        if r is None: return None
        g = pd.DataFrame(r.reshape(len(BANDS), -1)[:, idx].T).groupby(key)
        m = g.median().reindex(use).to_numpy("float32"); c = g[0].count().reindex(use).to_numpy()
        m[c < np.maximum(4, .5 * n[use])] = np.nan          # at least half of the field clear
        return kv[0], m
    R = [r for r in outer.map(one, S.items()) if r is not None]
    X = np.stack([m for _, m in R], 1); e = d.iloc[use]; p = e.representative_point()
    np.savez_compressed(out + ".tmp.npz", X=np.where(np.isnan(X), -1, X).round().astype("int16"), dates=np.array([k for k, _ in R]), c=e.c.to_numpy("int8"), code=e.code.to_numpy("int16"), ha=e.ha.to_numpy("float32"), xy=np.c_[p.x, p.y].astype("float32"))
    os.replace(out + ".tmp.npz", out)
    return f"{b['id']} {y}: {len(use)} fields, {len(R)}/{len(S)} dates, median clear per field {int(np.median((~np.isnan(X[..., 0])).sum(1)))}, {time.time()-t:.0f} s"


os.makedirs("data/proc/series", exist_ok=True)
geo = lambda e, b: shape(transform_geom(f"EPSG:{e}", "EPSG:4326", mapping(box(*b))))
center = {}                       # one search area per tile: the box around its blocks
for t in {b["tile"] for b in blocks}:
    g = [b for b in blocks if b["tile"] == t]; m = np.array([b["box"] for b in g])
    center[t] = mapping(geo(g[0]["epsg"], [*m[:, :2].min(0), *m[:, 2:].max(0)]))
with ThreadPoolExecutor(32) as pool, ThreadPoolExecutor(8) as outer:
    for b, y in jobs:
        try: m = work(b, y, pool, outer)
        except Exception: print("FAILED", b["id"], y, traceback.format_exc()[-300:], flush=True); continue
        if m:
            print(m, flush=True); done += 1
            if done >= limit: break
print("part finished", part)
