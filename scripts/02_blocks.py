"""Choose 10 km blocks: NRW in 4 folds, Brandenburg only for testing. Blocks sit inside one Sentinel-2 tile."""
import json, numpy as np, geopandas as gpd, pyogrio, planetary_computer, pystac_client
from common import *
rng = np.random.default_rng(9); cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
out = []
for key, epsg, tiles, want in (("nrw2026", 25832, ["32ULB", "32ULC", "32UMB", "32UMC"], 40), ("bb2026", 25833, ["33UUT", "33UVT", "33UUU", "33UVU", "33UUV", "33UVV"], 30)):
    d = pyogrio.read_dataframe(f"data/proc/{key}.gpkg"); d["c"] = d.code.map(cls); d = d[d.c >= 0]
    p = d.representative_point(); d["x"], d["y"] = p.x, p.y; d["arable"] = d.c != 9
    cand = []
    for t in tiles:
        it = next(cat.search(collections=["sentinel-2-l2a"], query={"s2:mgrs_tile": {"eq": t}}, datetime="2026-07-01/2026-07-20", max_items=1).items())
        tr = it.assets["B05"].extra_fields.get("proj:transform") or it.properties.get("proj:transform")
        x0, y0 = (tr[2], tr[5]) if tr else (it.assets["B05"].extra_fields["proj:bbox"][0], it.assets["B05"].extra_fields["proj:bbox"][3])
        i, j = ((d.x - x0) // 10000).astype(int), ((y0 - d.y) // 10000).astype(int); m = i.between(0, 9) & j.between(0, 9)
        for (a, b), g in d[m & d.arable].groupby([i[m], j[m]]):
            if len(g) >= (250 if epsg == 25832 else 100):   # fields in Brandenburg are much larger
                cand.append(dict(tile=t, box=[x0 + a * 1e4, y0 - (b + 1) * 1e4, x0 + (a + 1) * 1e4, y0 - b * 1e4], n=len(g), epsg=epsg, state=key[:-4]))
    keep = []
    for k in rng.permutation(len(cand)):          # at least 14 km between block centres, so blocks do not touch
        c = cand[k]
        if all(np.hypot(c["box"][0] - o["box"][0], c["box"][1] - o["box"][1]) > 14000 for o in keep): keep.append(c)
        if len(keep) == want: break
    print(key, "candidates", len(cand), "kept", len(keep), {t: sum(o["tile"] == t for o in keep) for t in tiles}, "arable fields", sum(o["n"] for o in keep))
    for k, o in enumerate(keep): o["id"] = f"{o['state']}{k:02d}"; o["fold"] = k % 4 if o["state"] == "nrw" else -1
    out += keep
json.dump(out, open("data/proc/blocks.json", "w"), indent=1)
