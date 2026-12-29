import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

ROOT = os.path.expanduser("~/aedes-sdm")
RES = os.path.join(ROOT, "results")
MAPS = os.path.join(RES, "maps")
os.makedirs(MAPS, exist_ok=True)

sys.path.insert(0, ROOT)
from predict_maps import load_grid, write_tif, write_png, get_thr  # noqa: E402


def free():
    gc.collect()
    torch.cuda.empty_cache()


def update_stats(short, key, proba, seconds):
    stats_path = os.path.join(MAPS, short + "_map_stats.json")
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
    thr = get_thr(short, key)
    stats[key] = dict(suitable_pct=float(100 * (proba >= thr).mean()),
                      mean_proba=float(proba.mean()), seconds=seconds)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)


def run(short, device="cuda"):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X_all, y_all = d["X"], d["y"]
    feat, land, lons, lats = load_grid()
    M = int(land.sum())
    pts = feat[land]
    pm_base = np.full(feat.shape[:2], np.nan, dtype=np.float32)

    def grid_predict(clf, chunk=2048):
        out = np.zeros(M, dtype=np.float32)
        for s in range(0, M, chunk):
            p = clf.predict_proba(pts[s:s + chunk])
            out[s:s + chunk] = (p[:, 1] if p.ndim > 1 else p).astype(np.float32)
            if (s // chunk) % 25 == 0:
                print("  predicted", min(s + chunk, M), "of", M, flush=True)
        return out

    def emit(key, title, proba, t0):
        pm = pm_base.copy()
        pm[land] = proba
        write_tif(pm, lons, lats, os.path.join(MAPS, short + "_" + key + ".tif"))
        write_png(pm, land, lons, lats, os.path.join(MAPS, short + "_" + key + ".png"),
                  "%s - %s" % (short, title))
        update_stats(short, title_key(key), proba, time.time() - t0)
        print(short, key, "map done", flush=True)

    def title_key(key):
        return {"tabpfn_zero": "TabPFN-zero", "tabpfn_ft": "TabPFN-FT",
                "tabicl_zero": "TabICL-zero", "tabicl_ft": "TabICL-FT",
                "lgbm": "LightGBM", "maxent": "MaxEnt"}[key]

    # ---- TabPFN zero-shot (with ignore_pretraining_limits) ----
    if not os.path.exists(os.path.join(MAPS, short + "_tabpfn_zero.tif")):
        free()
        t0 = time.time()
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            clf = TabPFNClassifier.create_default_for_version(
                ModelVersion.V2, device=device, n_estimators=8, random_state=0,
                ignore_pretraining_limits=True)
            clf.fit(X_all, y_all)
            proba = grid_predict(clf)
            emit("tabpfn_zero", "TabPFN v2 zero-shot", proba, t0)
        except Exception as e:
            print(short, "tabpfn_zero FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    # ---- TabPFN fine-tuned ----
    if not os.path.exists(os.path.join(MAPS, short + "_tabpfn_ft.tif")):
        free()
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
            proba = grid_predict(clf)
            emit("tabpfn_ft", "TabPFN v2 fine-tuned", proba, t0)
        except Exception as e:
            print(short, "tabpfn_ft FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    # ---- TabICL zero-shot ----
    if not os.path.exists(os.path.join(MAPS, short + "_tabicl_zero.tif")):
        free()
        t0 = time.time()
        try:
            from tabicl import TabICLClassifier
            clf = TabICLClassifier(device=device, random_state=0)
            clf.fit(X_all, y_all)
            proba = grid_predict(clf, chunk=16384)
            emit("tabicl_zero", "TabICL zero-shot", proba, t0)
        except Exception as e:
            print(short, "tabicl_zero FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    # ---- TabICL fine-tuned ----
    if not os.path.exists(os.path.join(MAPS, short + "_tabicl_ft.tif")):
        free()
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
            proba = grid_predict(clf, chunk=16384)
            emit("tabicl_ft", "TabICL fine-tuned", proba, t0)
        except Exception as e:
            print(short, "tabicl_ft FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    # ---- LightGBM ----
    if not os.path.exists(os.path.join(MAPS, short + "_lgbm.tif")):
        free()
        t0 = time.time()
        try:
            from lightgbm import LGBMClassifier
            clf = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                                 n_jobs=16, random_state=0, verbose=-1)
            clf.fit(X_all, y_all)
            proba = clf.predict_proba(pts)[:, 1].astype(np.float32)
            emit("lgbm", "LightGBM", proba, t0)
        except Exception as e:
            print(short, "lgbm FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    # ---- MaxEnt ----
    if not os.path.exists(os.path.join(MAPS, short + "_maxent.tif")):
        free()
        t0 = time.time()
        try:
            from elapid import MaxentModel
            clf = MaxentModel(feature_types=["linear", "hinge", "product"])
            clf.fit(X_all, y_all)
            proba = clf.predict(pts).astype(np.float32)
            emit("maxent", "MaxEnt", proba, t0)
        except Exception as e:
            print(short, "maxent FAILED:", repr(e)[:300], flush=True)
        del clf
        free()

    print(short, "MAP_FINISH DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

