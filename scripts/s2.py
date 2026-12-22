"""Sentinel-2 access: list scenes of one tile and read 10 km windows at 20 m from Planetary Computer."""
import os, time, json
from concurrent.futures import ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MULTIRANGE="YES",
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="40", GDAL_CACHEMAX="256", VSI_CACHE="FALSE")
from scipy.ndimage import binary_dilation
import numpy as np, rasterio, planetary_computer as pc, pystac, pystac_client
from rasterio.windows import from_bounds

BANDS = ["B02", "B03", "B04", "B05", "B8A", "B11", "B12"]
API = "https://planetarycomputer.microsoft.com/api/stac/v1"


def scenes(tile, start, end, cloud=70, at=None):
    """One item per date (the newest processing), sorted by date. `at` (GeoJSON area of all blocks in the tile) makes the search fast; the answer is kept on disk per tile."""
    f = f"data/proc/scenes/{tile}_{end}_{cloud}.json"
    if os.path.exists(f): return {k: pystac.Item.from_dict(v) for k, v in json.load(open(f)).items()}
    for k in range(5):
        try:
            it = pystac_client.Client.open(API).search(collections=["sentinel-2-l2a"], datetime=f"{start}/{end}", limit=250, intersects=at,
                 query={"s2:mgrs_tile": {"eq": tile}, "eo:cloud_cover": {"lt": cloud}}).item_collection()
            break
        except Exception:
            if k == 4: raise
            time.sleep(3 * (k + 1))
    d = {}
    for i in sorted(it, key=lambda i: i.properties.get("s2:generation_time", "")):
        d[i.datetime.strftime("%Y-%m-%d")] = i
    d = dict(sorted(d.items())); os.makedirs("data/proc/scenes", exist_ok=True)
    json.dump({k: v.to_dict() for k, v in d.items()}, open(f + f".{os.getpid()}", "w")); os.replace(f + f".{os.getpid()}", f)
    return d


def _read(href, box, n=500):
    for k in range(4):
        try:
            with rasterio.open(pc.sign(href)) as s:
                w = from_bounds(*box, s.transform)
                return s.read(1, window=w, out_shape=(n, n), boundless=False)
        except Exception:
            if k == 3: raise
            time.sleep(2 * (k + 1))


def offset(item):
    """Reflectance offset since processing baseline 04.00."""
    return 1000 if float(item.properties.get("s2:processing_baseline", "0")) >= 4.0 else 0


def read_scene(item, box, pool):
    """(bands, 500, 500) as float32 reflectance x 10000 with cloud and shadow set to nan, or None when too little is clear."""
    scl = _read(item.assets["SCL"].href, box)
    bad = binary_dilation(np.isin(scl, (3, 8, 9, 10)), iterations=2)       # cloud and cloud shadow, 40 m wider
    clear = np.isin(scl, (4, 5, 6)) & ~bad
    if clear.mean() < .05: return None
    b = np.stack(list(pool.map(lambda x: _read(item.assets[x].href, box), BANDS))).astype("float32")
    ok = clear & (b > 0).all(0)
    b = np.clip(b - offset(item), 1, 12000); b[:, ~ok] = np.nan
    return b
