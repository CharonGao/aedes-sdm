import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from tabpfn import TabPFNClassifier

ROOT = os.path.expanduser("~/aedes-sdm")
PREP = os.path.join(ROOT, "prepared2")
OUT = os.path.join(ROOT, "results3")
os.makedirs(OUT, exist_ok=True)
V3_CKPT = os.path.join(ROOT, "weights/v3/tabpfn-v3-classifier-v3_default.ckpt")


def max_tss(y, p):
    best, bt = -1.0, 0.5
    for t in np.linspace(0.02, 0.98, 193):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        tss = sens + spec - 1.0
        if tss > best:
            best, bt = tss, t
    return best, bt


def balanced_ensemble_predict(Xtr, ytr, Xte, n_members=16, seed=0):
    """Paper-style ensemble: each member = all presences + equal random background."""
    rng = np.random.default_rng(seed)
    pres = np.where(ytr == 1)[0]
    bg = np.where(ytr == 0)[0]
    n_pres = len(pres)
    probs = np.zeros(len(Xte), dtype=np.float64)
    for m in range(n_members):
        bg_sel = rng.choice(bg, size=n_pres, replace=(len(bg) < n_pres))
        idx = np.concatenate([pres, bg_sel])
        clf = TabPFNClassifier(model_path=V3_CKPT, device="cuda", n_estimators=1,
                               random_state=1000 + m)
        clf.fit(Xtr[idx], ytr[idx])
        p = clf.predict_proba(Xte)
        probs += (p[:, 1] if p.ndim > 1 else p).astype(np.float64)
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    return probs / n_members


def run(short, n_members=16):
    d = np.load(os.path.join(PREP, short + "_modeling.npz"))
    X, y, folds, rhold = d["X"], d["y"], d["folds"], d["rhold"]
    res = {"species": short}
    block_pred = np.zeros(len(y), dtype=np.float32)
    rand_pred = np.zeros(len(y), dtype=np.float32)

    # ---- spatial block CV ----
    t0 = time.time()
    aucs, tsss, thrs = [], [], []
    for k in range(5):
        tr = folds != k
        te = folds == k
        p = balanced_ensemble_predict(X[tr], y[tr], X[te], n_members, seed=100 + k)
        block_pred[te] = p.astype(np.float32)
        auc = roc_auc_score(y[te], p)
        tss, thr = max_tss(y[te], p)
        aucs.append(float(auc)); tsss.append(float(tss)); thrs.append(float(thr))
        print(short, "block fold", k, "auc=%.4f tss=%.4f" % (auc, tss), flush=True)
    res["block"] = dict(auc=aucs, tss=tsss, thr=thrs,
                        auc_mean=float(np.mean(aucs)), tss_mean=float(np.mean(tsss)),
                        thr_mean=float(np.mean(thrs)), seconds=float(time.time() - t0))

    # ---- random 20% hold-out CV ----
    t0 = time.time()
    p = balanced_ensemble_predict(X[~rhold], y[~rhold], X[rhold], n_members, seed=777)
    rand_pred[rhold] = p.astype(np.float32)
    auc = roc_auc_score(y[rhold], p)
    tss, thr = max_tss(y[rhold], p)
    res["random"] = dict(auc=float(auc), tss=float(tss), thr=float(thr),
                         seconds=float(time.time() - t0))
    print(short, "random hold-out auc=%.4f tss=%.4f" % (auc, tss), flush=True)

    # ---- full-fit in-sample predictions (for spatial-drop / calibration / effort) ----
    t0 = time.time()
    p_full = balanced_ensemble_predict(X, y, X, n_members, seed=4242)
    res["full"] = dict(seconds=float(time.time() - t0))
    print(short, "full-fit done", flush=True)

    np.savez(os.path.join(OUT, short + "_tabpfn3_preds.npz"),
             y=y, folds=folds, rhold=rhold, effort=d["effort"],
             block_pred=block_pred, rand_pred=rand_pred, full_pred=p_full.astype(np.float32))
    with open(os.path.join(OUT, short + "_tabpfn3.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(short, "TABPFN3 DEFAULT DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

