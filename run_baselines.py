import json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.expanduser("~/aedes-sdm")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except Exception:
    HAS_LGB = False
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    from elapid import MaxentModel
    HAS_ELAPID = True
except Exception:
    HAS_ELAPID = False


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


def make_models():
    models = {}
    if HAS_LGB:
        models["LightGBM"] = LGBMClassifier(n_estimators=600, learning_rate=0.05,
                                            num_leaves=31, n_jobs=16, random_state=0, verbose=-1)
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05,
                                          tree_method="hist", n_jobs=16, random_state=0)
    models["RandomForest"] = RandomForestClassifier(n_estimators=500, n_jobs=16, random_state=0)
    models["GLM"] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if HAS_ELAPID:
        models["MaxEnt"] = MaxentModel(feature_types=["linear", "hinge", "product"])
    return models


def run_species(short):
    d = np.load(os.path.join(ROOT, "prepared", short + "_modeling.npz"))
    X, y, folds = d["X"], d["y"], d["folds"]
    models = make_models()
    rows = []
    for name, model in models.items():
        t0 = time.time()
        fold_auc, fold_tss, fold_thr = [], [], []
        try:
            for k in range(5):
                tr = folds != k
                te = folds == k
                model.fit(X[tr], y[tr])
                p = model.predict_proba(X[te])[:, 1]
                auc = roc_auc_score(y[te], p)
                tss, thr = max_tss(y[te], p)
                fold_auc.append(auc)
                fold_tss.append(tss)
                fold_thr.append(thr)
            rows.append(dict(species=short, model=name, n_folds=5,
                             auc_mean=float(np.mean(fold_auc)), auc_std=float(np.std(fold_auc)),
                             tss_mean=float(np.mean(fold_tss)), tss_std=float(np.std(fold_tss)),
                             threshold_mean=float(np.mean(fold_thr)),
                             seconds=float(time.time() - t0), folds_auc=fold_auc, folds_tss=fold_tss))
            print(short, name, "AUC=%.4f+-%.4f TSS=%.4f" % (np.mean(fold_auc), np.std(fold_auc), np.mean(fold_tss)), flush=True)
        except Exception as e:
            print(short, name, "FAILED:", repr(e)[:200], flush=True)
            rows.append(dict(species=short, model=name, error=repr(e)[:300]))
    with open(os.path.join(OUT, short + "_baselines.json"), "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(short, "baselines done", flush=True)


if __name__ == "__main__":
    for sp in ["albopictus", "aegypti"]:
        run_species(sp)
    print("BASELINES ALL DONE", flush=True)

