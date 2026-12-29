import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/aedes-sdm")
RES = os.path.join(ROOT, "results")
MAPS = os.path.join(RES, "maps")

sys.path.insert(0, ROOT)
from predict_maps import load_grid, write_tif, write_png, get_thr  # noqa: E402


def run(short):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X_all, y_all = d["X"], d["y"]
    feat, land, lons, lats = load_grid()
    M = int(land.sum())
    pts = feat[land]
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    t0 = time.time()
    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda",
                                                      n_estimators=8, random_state=0,
                                                      ignore_pretraining_limits=True)
    clf.fit(X_all, y_all)
    out = np.zeros(M, dtype=np.float32)
    for s in range(0, M, 2048):
        p = clf.predict_proba(pts[s:s + 2048])
        out[s:s + 2048] = (p[:, 1] if p.ndim > 1 else p).astype(np.float32)
        if (s // 2048) % 25 == 0:
            print("  predicted", min(s + 2048, M), "of", M, flush=True)
    pm = np.full(feat.shape[:2], np.nan, dtype=np.float32)
    pm[land] = out
    write_tif(pm, lons, lats, os.path.join(MAPS, short + "_tabpfn_zero.tif"))
    write_png(pm, land, lons, lats, os.path.join(MAPS, short + "_tabpfn_zero.png"),
              "%s - TabPFN v2 zero-shot" % short)
    thr = get_thr(short, "TabPFN-zero")
    stats_path = os.path.join(MAPS, short + "_map_stats.json")
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
    stats["TabPFN-zero"] = dict(suitable_pct=float(100 * (out >= thr).mean()),
                                mean_proba=float(out.mean()),
                                seconds=float(time.time() - t0))
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(short, "ZERO-SHOT MAP FIXED", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

