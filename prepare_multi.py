import json, os
import numpy as np
import pandas as pd
import rasterio
from sklearn.model_selection import GroupKFold

ROOT = os.path.expanduser("~/aedes-sdm")
DATA = os.path.join(ROOT, "data")
ENV = os.path.join(DATA, "env")
OUT = os.path.join(ROOT, "prepared2")
os.makedirs(OUT, exist_ok=True)

KEEP_BASIS = {"HUMAN_OBSERVATION", "PRESERVED_SPECIMEN", "OCCURRENCE", "OBSERVATION",
              "MACHINE_OBSERVATION", "MATERIAL_SAMPLE"}
N_PRES = 4000
BG_RATIO = 2

SPECIES = [
    ("albopictus", "Aedes albopictus", ["albopictus.jsonl", "albopictus_inat.jsonl"]),
    ("aegypti", "Aedes aegypti", ["aegypti_inat.jsonl"]),
    ("cpipiens", "Culex pipiens", ["cpipiens_inat.jsonl"]),
    ("avexans", "Aedes vexans", ["avexans_inat.jsonl"]),
    ("ajaponicus", "Aedes japonicus", ["ajaponicus_inat.jsonl"]),
    ("cquinque", "Culex quinquefasciatus", ["cquinque_inat.jsonl"]),
    ("cannulata", "Culiseta annulata", ["cannulata_inat.jsonl"]),
    ("pferox", "Psorophora ferox", ["pferox_inat.jsonl"]),
    ("cperturbans", "Coquillettidia perturbans", ["cperturbans_inat.jsonl"]),
    ("atriseriatus", "Aedes triseriatus", ["atriseriatus_inat.jsonl"]),
]


def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs


def find_rasters():
    bios = {}
    for f in os.listdir(ENV):
        if f.endswith(".tif") and "_bio_" in f:
            res = f.split("_")[1]
            bios.setdefault(res, []).append(f)
    for res in ("2.5m", "5m", "10m"):
        if len(bios.get(res, [])) == 19:
            bio_files = sorted(os.path.join(ENV, f) for f in bios[res])
            elev_file = os.path.join(ENV, "wc2.1_%s_elev.tif" % res)
            if os.path.exists(elev_file):
                return bio_files, elev_file, res
    raise RuntimeError("no rasters")


bio_files, elev_file, ENV_RES = find_rasters()
raster_files = bio_files + [elev_file]
print("using resolution:", ENV_RES, "rasters:", len(raster_files))


def sample_env(lons, lats):
    out = np.full((len(lons), len(raster_files)), np.nan, dtype=np.float32)
    if len(lons) == 0:
        return out
    for j, path in enumerate(raster_files):
        with rasterio.open(path) as src:
            vals = []
            for s in src.sample(zip(lons, lats), masked=True):
                vals.append(np.ma.filled(s, -32768 if s.dtype.kind == "i" else np.nan))
            vals = np.array(vals, dtype=np.float32)[:, 0]
        out[:, j] = vals
    out[np.abs(out) > 1e30] = np.nan
    out[out == -32768] = np.nan
    return out


# ---------------- effort surface (all species' raw presence cells, 0.1 deg) ----------------
effort = {}
for short, name, srcs in SPECIES:
    for fn in srcs:
        p = os.path.join(DATA, "gbif", fn)
        if not os.path.exists(p):
            continue
        for r in load_jsonl(p):
            lat = r.get("decimalLatitude")
            lon = r.get("decimalLongitude")
            if lat is None or lon is None:
                continue
            cx = int(np.floor(lon / 0.1))
            cy = int(np.floor(lat / 0.1))
            effort[(cx, cy)] = effort.get((cx, cy), 0) + 1
eff_cx = np.array([k[0] for k in effort], dtype=np.int64)
eff_cy = np.array([k[1] for k in effort], dtype=np.int64)
eff_n = np.array(list(effort.values()), dtype=np.int64)
np.savez(os.path.join(OUT, "effort.npz"), cx=eff_cx, cy=eff_cy, n=eff_n)
print("effort cells:", len(eff_cx), "total records:", int(eff_n.sum()))


def effort_at(lons, lats):
    cx = np.floor(np.asarray(lons) / 0.1).astype(np.int64)
    cy = np.floor(np.asarray(lats) / 0.1).astype(np.int64)
    lut = {(x, y): v for x, y, v in zip(eff_cx, eff_cy, eff_n)}
    return np.array([lut.get((x, y), 0) for x, y in zip(cx, cy)], dtype=np.int64)


# ---------------- land grid (once) ----------------
with rasterio.open(elev_file) as src:
    land = src.read(1, masked=True)
    transform = src.transform
rows_idx, cols_idx = np.where(~land.mask)
del land
land_lons = np.array(list(rasterio.transform.xy(transform, rows_idx, cols_idx))[0])
land_lats = np.array(list(rasterio.transform.xy(transform, rows_idx, cols_idx))[1])
print("land cells:", len(land_lons))

stats = []
pool_parts = []

for si, (short, name, srcs) in enumerate(SPECIES):
    recs = []
    for fn in srcs:
        p = os.path.join(DATA, "gbif", fn)
        if os.path.exists(p):
            recs.extend(load_jsonl(p))
    print(short, "raw records:", len(recs))
    rows = []
    for r in recs:
        lat = r.get("decimalLatitude")
        lon = r.get("decimalLongitude")
        if lat is None or lon is None:
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        if r.get("basisOfRecord") not in KEEP_BASIS:
            continue
        status = r.get("occurrenceStatus")
        if status and status not in ("PRESENT", "DETECTED"):
            continue
        unc = r.get("coordinateUncertaintyInMeters")
        if unc is not None and unc > 10000:
            continue
        year = r.get("year")
        rows.append((lon, lat, year if year else -1, r.get("basisOfRecord") or "",
                     r.get("countryCode") or "", r.get("key")))
    df = pd.DataFrame(rows, columns=["lon", "lat", "year", "basis", "country", "key"])
    n_basic = len(df)
    df["cx"] = np.floor(df["lon"] / 0.1).astype(np.int64)
    df["cy"] = np.floor(df["lat"] / 0.1).astype(np.int64)
    df = df.drop_duplicates(subset=["cx", "cy"]).drop(columns=["cx", "cy"])
    n_thin = len(df)
    env = sample_env(df["lon"].values, df["lat"].values)
    keep = ~np.isnan(env).any(axis=1)
    df = df[keep].reset_index(drop=True)
    env = env[keep]
    n_land = len(df)
    print(short, "basic:", n_basic, "thin:", n_thin, "land:", n_land)

    edf = pd.concat([df.reset_index(drop=True),
                     pd.DataFrame(env, columns=["bio%d" % (i + 1) for i in range(19)] + ["elev"])], axis=1)
    edf["species"] = short
    edf.to_csv(os.path.join(OUT, short + "_presences.csv"), index=False)

    # ---- background ----
    rng = np.random.default_rng(42)
    n_bg = BG_RATIO * N_PRES
    cand = rng.choice(len(land_lons), size=min(n_bg * 4, len(land_lons)), replace=False)
    bg_lon = land_lons[cand]
    bg_lat = land_lats[cand]
    pres_key = set(zip(np.floor(edf["lon"] / 0.1).astype(np.int64),
                       np.floor(edf["lat"] / 0.1).astype(np.int64)))
    ok = [i for i in range(len(bg_lon))
          if (np.floor(bg_lon[i] / 0.1).astype(np.int64), np.floor(bg_lat[i] / 0.1).astype(np.int64)) not in pres_key]
    bg_lon, bg_lat = bg_lon[ok], bg_lat[ok]
    bg_env = sample_env(bg_lon, bg_lat)
    keep = ~np.isnan(bg_env).any(axis=1)
    bg_lon, bg_lat, bg_env = bg_lon[keep], bg_lat[keep], bg_env[keep]
    take = rng.choice(len(bg_lon), size=n_bg, replace=False)
    bg_lon, bg_lat, bg_env = bg_lon[take], bg_lat[take], bg_env[take]

    # ---- modeling subset ----
    pres_take = rng.choice(len(edf), size=min(N_PRES, len(edf)), replace=False)
    pres = edf.iloc[pres_take].reset_index(drop=True)
    feat_cols = ["bio%d" % (i + 1) for i in range(19)] + ["elev"]
    X = np.vstack([pres[feat_cols].values.astype(np.float32), bg_env])
    y = np.concatenate([np.ones(len(pres), dtype=np.int64), np.zeros(n_bg, dtype=np.int64)])
    lons = np.concatenate([pres["lon"].values, bg_lon])
    lats = np.concatenate([pres["lat"].values, bg_lat])
    effort_vec = effort_at(lons, lats)

    blocks = (np.floor((lons + 180) / 5) * 1000 + np.floor((lats + 90) / 5)).astype(np.int64)
    folds = -np.ones(len(y), dtype=np.int64)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, blocks)):
        folds[te] = k
    assert (folds >= 0).all()

    # random 20% hold-out (stratified), same across models
    rng2 = np.random.default_rng(0)
    rhold = np.zeros(len(y), dtype=bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        take = rng2.choice(idx, size=max(1, int(round(0.2 * len(idx)))), replace=False)
        rhold[take] = True

    np.savez(os.path.join(OUT, short + "_modeling.npz"),
             X=X, y=y, lons=lons, lats=lats, blocks=blocks, folds=folds,
             rhold=rhold, effort=effort_vec, n_pres=len(pres), n_bg=n_bg)
    print(short, "modeling:", X.shape, "pres:", len(pres), "effort mean:", float(effort_vec.mean()))

    pool_parts.append((X, y, lons, lats, blocks, folds, rhold, effort_vec,
                       np.full(len(y), si, dtype=np.int64)))
    stats.append(dict(species=short, name=name, raw=len(recs), basic=n_basic,
                      thin=n_thin, land=n_land, n_pres=len(pres), n_bg=n_bg))

Xp = np.vstack([p[0] for p in pool_parts])
yp = np.concatenate([p[1] for p in pool_parts])
np.savez(os.path.join(OUT, "pooled.npz"),
         X=Xp, y=yp,
         species=np.concatenate([p[8] for p in pool_parts]),
         folds=np.concatenate([p[5] for p in pool_parts]),
         rhold=np.concatenate([p[6] for p in pool_parts]),
         effort=np.concatenate([p[7] for p in pool_parts]))
pd.DataFrame(stats).to_csv(os.path.join(OUT, "species_stats.csv"), index=False)
print(pd.DataFrame(stats).to_string())
print("PREPARE MULTI DONE")

