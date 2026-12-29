import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import rasterio
from rasterio.transform import from_origin

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/aedes-sdm")
ENV = os.path.join(ROOT, "data", "env")
OUT = os.path.join(ROOT, "results", "maps")
os.makedirs(OUT, exist_ok=True)

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except Exception:
    HAS_LGB = False
try:
    from elapid import MaxentModel
    HAS_ELAPID = True
except Exception:
    HAS_ELAPID = False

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
                return bio_files, elev_file
    raise RuntimeError("no worldclim rasters found")


def aggregate_raster(path, block):
    with rasterio.open(path) as src:
        a = src.read(1, masked=True)
    if a.dtype.kind == "i":
        arr = a.filled(-32768).astype(np.float32)
    else:
        arr = a.filled(np.nan).astype(np.float32)
    arr[np.abs(arr) > 1e30] = np.nan
    arr[arr == -32768] = np.nan
    H, W = arr.shape
    h, w = H // block, W // block
    arr = arr[: h * block, : w * block]
    grid = arr.reshape(h, block, w, block)
    out = np.nanmean(grid, axis=(1, 3))
    return out


def load_grid():
    bio_files, elev_file = find_rasters()
    with rasterio.open(bio_files[0]) as src:
        cols = src.width
    block = cols // 1440 if cols % 1440 == 0 else cols // 720
    print("aggregation block:", block, flush=True)
    layers = [aggregate_raster(p, block) for p in bio_files] + [aggregate_raster(elev_file, block)]
    feat = np.stack(layers, axis=-1)  # (H, W, 20)
    land = ~np.isnan(feat[:, :, 0])
    lons = -180.0 + 0.125 + np.arange(feat.shape[1]) * 0.25
    lats = 90.0 - 0.125 - np.arange(feat.shape[0]) * 0.25
    return feat, land, lons, lats


def get_thr(species, model_key):
    def _read(fn):
        try:
            with open(os.path.join(ROOT, "results", fn)) as f:
                return json.load(f)
        except Exception:
            return None
    if model_key == "TabPFN-zero":
        j = _read(species + "_tabpfn.json")
        return (j or {}).get("zero_shot", {}).get("thr_mean", 0.5)
    if model_key == "TabPFN-FT":
        j = _read(species + "_tabpfn.json")
        return (j or {}).get("fine_tuned", {}).get("thr_mean", 0.5)
    if model_key == "TabICL-zero":
        j = _read(species + "_tabicl.json")
        return (j or {}).get("zero_shot", {}).get("thr_mean", 0.5)
    if model_key == "TabICL-FT":
        j = _read(species + "_tabicl.json")
        return (j or {}).get("fine_tuned", {}).get("thr_mean", 0.5)
    j = _read(species + "_baselines.json")
    if j:
        for row in j:
            if row.get("model") == model_key:
                return row.get("threshold_mean", 0.5)
    return 0.5


def write_tif(proba_map, lons, lats, path):
    transform = from_origin(float(lons[0]) - 0.125, float(lats[0]) + 0.125, 0.25, 0.25)
    with rasterio.open(path, "w", driver="GTiff", height=proba_map.shape[0],
                       width=proba_map.shape[1], count=1, dtype="float32",
                       crs="EPSG:4326", transform=transform, nodata=-9999.0) as dst:
        dst.write(np.where(np.isnan(proba_map), -9999.0, proba_map).astype(np.float32), 1)


def write_png(proba_map, land, lons, lats, path, title):
    X, Y = np.meshgrid(lons, lats)
    fig, ax = plt.subplots(figsize=(16, 8))
    pm = np.where(land, proba_map, np.nan)
    im = ax.imshow(pm, extent=[-180, 180, -90, 90], origin="upper",
                   cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.contour(X, Y, land.astype(np.float32), levels=[0.5], colors="black", linewidths=0.3)
    fig.colorbar(im, ax=ax, shrink=0.7, label="suitability probability")
    ax.set_title(title)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(short, device="cuda"):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X_all, y_all = d["X"], d["y"]
    print(short, "grid building ...", flush=True)
    feat, land, lons, lats = load_grid()
    M = int(land.sum())
    pts = feat[land]  # (M, 20)
    print(short, "land cells:", M, flush=True)
    stats = {}

    def grid_predict_chunks(clf, chunk=2048):
        out = np.zeros(M, dtype=np.float32)
        for s in range(0, M, chunk):
            p = clf.predict_proba(pts[s:s + chunk])
            out[s:s + chunk] = (p[:, 1] if p.ndim > 1 else p).astype(np.float32)
            if (s // chunk) % 25 == 0:
                print("  predicted", min(s + chunk, M), "of", M, flush=True)
        return out

    # ---- TabPFN zero-shot ----
    t0 = time.time()
    try:
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device=device,
                                                          n_estimators=8, random_state=0)
        clf.fit(X_all, y_all)
        proba = grid_predict_chunks(clf)
        pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
        pm[land] = proba
        write_tif(pm, lons, lats, os.path.join(OUT, short + "_tabpfn_zero.tif"))
        write_png(pm, land, lons, lats, os.path.join(OUT, short + "_tabpfn_zero.png"),
                  "%s - TabPFN v2 zero-shot" % short)
        thr = get_thr(short, "TabPFN-zero")
        stats["TabPFN-zero"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                    mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
        del clf
        gc.collect()
        print(short, "TabPFN-zero map done", flush=True)
    except Exception as e:
        print(short, "TabPFN-zero map FAILED:", repr(e)[:300], flush=True)
        stats["TabPFN-zero"] = dict(error=repr(e)[:300])

    # ---- TabPFN fine-tuned ----
    t0 = time.time()
    try:
        from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier
        clf = FinetunedTabPFNClassifier(
            device=device, model_version="v2", epochs=25, learning_rate=1e-5,
            lr_warmup_only=True, eval_metric="roc_auc", early_stopping=True,
            early_stopping_patience=6, n_finetune_ctx_plus_query_samples=10000,
            n_estimators_finetune=2, n_estimators_validation=2,
            n_estimators_final_inference=4, use_activation_checkpointing=True,
            time_limit=5400, random_state=0)
        clf.fit(X_all, y_all)
        proba = grid_predict_chunks(clf)
        pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
        pm[land] = proba
        write_tif(pm, lons, lats, os.path.join(OUT, short + "_tabpfn_ft.tif"))
        write_png(pm, land, lons, lats, os.path.join(OUT, short + "_tabpfn_ft.png"),
                  "%s - TabPFN v2 fine-tuned" % short)
        thr = get_thr(short, "TabPFN-FT")
        stats["TabPFN-FT"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                  mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
        del clf
        gc.collect()
        print(short, "TabPFN-FT map done", flush=True)
    except Exception as e:
        print(short, "TabPFN-FT map FAILED:", repr(e)[:300], flush=True)
        stats["TabPFN-FT"] = dict(error=repr(e)[:300])

    # ---- TabICL zero-shot ----
    t0 = time.time()
    try:
        from tabicl import TabICLClassifier
        clf = TabICLClassifier(device=device, random_state=0)
        clf.fit(X_all, y_all)
        proba = grid_predict_chunks(clf, chunk=16384)
        pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
        pm[land] = proba
        write_tif(pm, lons, lats, os.path.join(OUT, short + "_tabicl_zero.tif"))
        write_png(pm, land, lons, lats, os.path.join(OUT, short + "_tabicl_zero.png"),
                  "%s - TabICL zero-shot" % short)
        thr = get_thr(short, "TabICL-zero")
        stats["TabICL-zero"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                    mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
        del clf
        gc.collect()
        print(short, "TabICL-zero map done", flush=True)
    except Exception as e:
        print(short, "TabICL-zero map FAILED:", repr(e)[:300], flush=True)
        stats["TabICL-zero"] = dict(error=repr(e)[:300])

    # ---- TabICL fine-tuned ----
    t0 = time.time()
    try:
        from tabicl import FinetunedTabICLClassifier
        rng = np.random.default_rng(0)
        n = len(y_all)
        val_idx = rng.choice(n, size=max(1, n // 10), replace=False)
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_idx] = True
        clf = FinetunedTabICLClassifier(device=device, epochs=50, early_stopping=True,
                                        patience=10, eval_metric="roc_auc",
                                        random_state=0, verbose=False)
        clf.fit(X_all[~val_mask], y_all[~val_mask],
                X_val=X_all[val_mask], y_val=y_all[val_mask])
        proba = grid_predict_chunks(clf, chunk=16384)
        pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
        pm[land] = proba
        write_tif(pm, lons, lats, os.path.join(OUT, short + "_tabicl_ft.tif"))
        write_png(pm, land, lons, lats, os.path.join(OUT, short + "_tabicl_ft.png"),
                  "%s - TabICL fine-tuned" % short)
        thr = get_thr(short, "TabICL-FT")
        stats["TabICL-FT"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                  mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
        del clf
        gc.collect()
        print(short, "TabICL-FT map done", flush=True)
    except Exception as e:
        print(short, "TabICL-FT map FAILED:", repr(e)[:300], flush=True)
        stats["TabICL-FT"] = dict(error=repr(e)[:300])

    # ---- LightGBM ----
    if HAS_LGB:
        t0 = time.time()
        try:
            clf = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                 n_jobs=16, random_state=0, verbose=-1)
            clf.fit(X_all, y_all)
            proba = clf.predict_proba(pts)[:, 1].astype(np.float32)
            pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
            pm[land] = proba
            write_tif(pm, lons, lats, os.path.join(OUT, short + "_lgbm.tif"))
            write_png(pm, land, lons, lats, os.path.join(OUT, short + "_lgbm.png"),
                      "%s - LightGBM" % short)
            thr = get_thr(short, "LightGBM")
            stats["LightGBM"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                     mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
            print(short, "LightGBM map done", flush=True)
        except Exception as e:
            print(short, "LightGBM map FAILED:", repr(e)[:300], flush=True)
            stats["LightGBM"] = dict(error=repr(e)[:300])

    # ---- MaxEnt ----
    if HAS_ELAPID:
        t0 = time.time()
        try:
            clf = MaxentModel(feature_types=["linear", "hinge", "product"])
            clf.fit(X_all, y_all)
            proba = clf.predict(pts).astype(np.float32)
            pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
            pm[land] = proba
            write_tif(pm, lons, lats, os.path.join(OUT, short + "_maxent.tif"))
            write_png(pm, land, lons, lats, os.path.join(OUT, short + "_maxent.png"),
                      "%s - MaxEnt" % short)
            thr = get_thr(short, "MaxEnt")
            stats["MaxEnt"] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                                   mean_proba=float(proba.mean()), seconds=float(time.time() - t0))
            print(short, "MaxEnt map done", flush=True)
        except Exception as e:
            print(short, "MaxEnt map FAILED:", repr(e)[:300], flush=True)
            stats["MaxEnt"] = dict(error=repr(e)[:300])

    with open(os.path.join(OUT, short + "_map_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(short, "MAPS DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    run(sp, dev)

