import gc, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier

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


def build_ft(eval_metric="roc_auc"):
    return FinetunedTabPFNClassifier(
        device="cuda", model_version="v2",
        epochs=25, learning_rate=1e-5, lr_warmup_only=True,
        eval_metric=eval_metric, early_stopping=True, early_stopping_patience=6,
        n_finetune_ctx_plus_query_samples=10000,
        n_estimators_finetune=2, n_estimators_validation=2, n_estimators_final_inference=4,
        use_activation_checkpointing=True, time_limit=3600, random_state=0)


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
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda",
                                                          n_estimators=8, random_state=0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1].astype(np.float32)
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
    for k in range(5):
        tr = folds != k
        te = folds == k
        try:
            ft = build_ft("roc_auc")
            ft.fit(X[tr], y[tr])
        except Exception as e:
            print("fold", k, "roc_auc config failed (%r), retry with log_loss" % (repr(e)[:150]), flush=True)
            gc.collect(); torch.cuda.empty_cache()
            ft = build_ft("log_loss")
            ft.fit(X[tr], y[tr])
        p = ft.predict_proba(X[te])[:, 1].astype(np.float32)
        ft_pred_all[te] = p
        auc = roc_auc_score(y[te], p)
        tss, thr = max_tss(y[te], p)
        ft_auc.append(float(auc)); ft_tss.append(float(tss)); ft_thr.append(float(thr))
        print("fine-tuned fold", k, "auc=%.4f tss=%.4f" % (auc, tss), flush=True)
        del ft
        gc.collect()
        torch.cuda.empty_cache()
    res["fine_tuned"] = dict(auc=ft_auc, tss=ft_tss, thr=ft_thr,
                             auc_mean=float(np.mean(ft_auc)), tss_mean=float(np.mean(ft_tss)),
                             thr_mean=float(np.mean(ft_thr)), seconds=float(time.time() - t0))
    te_preds["fine_tuned"] = ft_pred_all
    print(short, "FINE-TUNED DONE", flush=True)

    with open(os.path.join(OUT, short + "_tabpfn.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez(os.path.join(OUT, short + "_tabpfn_preds.npz"),
             y=y, folds=folds,
             zero_shot=zs_pred_all, fine_tuned=ft_pred_all)
    print(short, "TABPFN ALL DONE", flush=True)


if __name__ == "__main__":
    sp = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    run(sp)

