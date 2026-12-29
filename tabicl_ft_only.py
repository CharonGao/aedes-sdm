import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")

ROOT = os.path.expanduser("~/aedes-sdm")
RES = os.path.join(ROOT, "results")
MAPS = os.path.join(RES, "maps")

sys.path.insert(0, ROOT)
from predict_maps import load_grid, write_tif, write_png, get_thr  # noqa: E402


def run(short, device="cuda"):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X_all, y_all = d["X"], d["y"]
    feat, land, lons, lats = load_grid()
    M = int(land.sum())
    pts = feat[land]

    from tabicl import FinetunedTabICLClassifier
    t0 = time.time()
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
    del X_all, y_all
    gc.collect()
    torch.cuda.empty_cache()

    out = np.zeros(M, dtype=np.float32)
    for s in range(0, M, 16384):
        p = clf.predict_proba(pts[s:s + 16384])
        out[s:s + 16384] = (p[:, 1] if p.ndim > 1 else p).astype(np.float32)
        if (s // 16384) % 5 == 0:
            print("  predicted", min(s + 16384, M), "of", M, flush=True)

    pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
    pm[land] = out
    write_tif(pm, lons, lats, os.path.join(MAPS, short + "_tabicl_ft.tif"))
    write_png(pm, land, lons, lats, os.path.join(MAPS, short + "_tabicl_ft.png"),
              "%s - TabICL fine-tuned" % short)
    stats_path = os.path.join(MAPS, short + "_map_stats.json")
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
    thr = get_thr(short, "TabICL-FT")
    stats["TabICL-FT"] = dict(suitable_pct=float(100 * (out >= thr).mean()),
                              mean_proba=float(out.mean()),
                              seconds=float(time.time() - t0))
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(short, "TABICL-FT MAP DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

