import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from tabicl import TabICLClassifier, FinetunedTabICLClassifier

ROOT = os.path.expanduser("~/aedes-sdm")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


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


def run(short):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X, y, folds = d["X"], d["y"], d["folds"]
    res = {"species": short}
    te_preds = {}

    # ---- zero-shot (in-context) ----
    t0 = time.time()
    zs_auc, zs_tss, zs_thr = [], [], []
    zs_pred_all = np.zeros(len(y), dtype=np.float32)
    for k in range(5):
        tr = folds != k
        te = folds == k
        clf = TabICLClassifier(device="cuda", random_state=0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])
        if p.ndim > 1:
            p = p[:, 1]
        p = p.astype(np.float32)
        zs_pred_all[te] = p
        auc = roc_auc_score(y[te], p)
        tss, thr = max_tss(y[te], p)
        zs_auc.append(float(auc)); zs_tss.append(float(tss)); zs_thr.append(float(thr))
        print("zero-shot fold", k, "auc=%.4f tss=%.4f" % (auc, tss), flush=True)
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    res["zero_shot"] = dict(auc=zs_auc, tss=zs_tss, thr=zs_thr,
                            auc_mean=float(np.mean(zs_auc)), tss_mean=float(np.mean(zs_tss)),
                            thr_mean=float(np.mean(zs_thr)), seconds=float(time.time() - t0))
    te_preds["zero_shot"] = zs_pred_all
    print(short, "ZERO-SHOT DONE", flush=True)

    # ---- fine-tuned ----
    t0 = time.time()
    ft_auc, ft_tss, ft_thr = [], [], []
    ft_pred_all = np.zeros(len(y), dtype=np.float32)
    rng = np.random.default_rng(0)
    for k in range(5):
        tr = folds != k
        te = folds == k
        tr_idx = np.where(tr)[0]
        val_idx = rng.choice(tr_idx, size=max(1, len(tr_idx) // 10), replace=False)
        val_mask = np.zeros(len(y), dtype=bool)
        val_mask[val_idx] = True
        trm = tr & ~val_mask
        clf = FinetunedTabICLClassifier(device="cuda", epochs=50,
                                        early_stopping=True, patience=10,
                                        eval_metric="roc_auc", random_state=0, verbose=False)
        clf.fit(X[trm], y[trm], X_val=X[val_mask], y_val=y[val_mask])
        p = clf.predict_proba(X[te])
        if p.ndim > 1:
            p = p[:, 1]
        p = p.astype(np.float32)
        ft_pred_all[te] = p
        auc = roc_auc_score(y[te], p)
        tss, thr = max_tss(y[te], p)
        ft_auc.append(float(auc)); ft_tss.append(float(tss)); ft_thr.append(float(thr))
        print("fine-tuned fold", k, "auc=%.4f tss=%.4f" % (auc, tss), flush=True)
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    res["fine_tuned"] = dict(auc=ft_auc, tss=ft_tss, thr=ft_thr,
                             auc_mean=float(np.mean(ft_auc)), tss_mean=float(np.mean(ft_tss)),
                             thr_mean=float(np.mean(ft_thr)), seconds=float(time.time() - t0))
    te_preds["fine_tuned"] = ft_pred_all
    print(short, "FINE-TUNED DONE", flush=True)

    with open(os.path.join(OUT, short + "_tabicl.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez(os.path.join(OUT, short + "_tabicl_preds.npz"),
             y=y, folds=folds,
             zero_shot=zs_pred_all, fine_tuned=ft_pred_all)
    print(short, "TABICL ALL DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

