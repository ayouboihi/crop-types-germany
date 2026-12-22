"""Read the zipped parcel files (no unpacking), keep crop parcels from 1 ha, one GeoPackage per state and year."""
import sys, time, pyogrio, pandas as pd, numpy as np
R = "data/raw/"
JOBS = {"nrw2026": (f"/vsizip/{R}nrw/LWK-TSCHLAG.zip/V_OD_LWK_TSCHLAG.shp", "CODE", "CODE_TXT", "AREA_HA", "AREA_HA >= 1"),
        **{f"nrw{y}": (f"/vsizip/{R}nrw_hist/LWK-TSCHLAG-HIST.zip/V_OD_LWK_TSCHLAG_HIST.shp", "CODE", "CODE_TXT", "AREA_HA", f"VALIDFROM = {y} AND AREA_HA >= 1") for y in (2023, 2024, 2025)},
        "bb2026": (f"/vsizip/{R}bb/antrag.zip/antrag_land_gem.shp", "code", "code_bez", "groesse", "tf_typ = 'HNF' AND groesse >= 1")}
for k in sys.argv[1:]:
    t = time.time(); path, c, n, a, w = JOBS[k]
    # text is cp1252 in both states; a column used in the filter must also be read, otherwise OGR finds nothing
    if k == "bb2026":
        d = pyogrio.read_dataframe(path, columns=[c, n, a, "tf_typ"], encoding="cp1252")
        print(d.tf_typ.value_counts().head(6).to_dict()); d = d[(d.tf_typ.str.strip() == "HNF") & (d[a] >= 1)].drop(columns="tf_typ")
    else:
        d = pyogrio.read_dataframe(path, columns=[c, n, a] + (["VALIDFROM"] if "VALID" in w else []), where=w, encoding="cp1252").drop(columns="VALIDFROM", errors="ignore")
    d = d.rename(columns={c: "code", n: "name", a: "ha"})
    d["code"] = pd.to_numeric(d.code, errors="coerce").fillna(0).astype(int); d = d[d.geometry.notna()]
    pyogrio.write_dataframe(d, f"data/proc/{k}.gpkg", layer="p")
    print(k, len(d), "parcels", round(d.ha.sum()), "ha", d.crs.to_epsg(), "sec", round(time.time() - t))
    d.groupby(["code", "name"]).ha.agg(["size", "sum"]).reset_index().to_csv(f"data/proc/codes_{k}.csv", index=False)
