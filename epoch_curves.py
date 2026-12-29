import gc, glob, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from tabpfn import TabPFNClassifier

ROOT = os.path.expanduser("~/aedes-sdm")
PREP = os.path.join(ROOT, "prepared2")
OUT = os.path.join(ROOT, "results3")


def quick_eval(short, ckpt, n_members=4, seed=5):
    d = np.load(os.path.join(PREP, short + "_modeling.npz"))
    X, y, folds = d["X"], d["y"], d["folds"]
    te = folds == 0
    tr = ~te
    rng = np.random.default_rng(seed)
    pres = np.where(y[tr] == 1)[0]
    bg = np.where(y[tr] == 0)[0]
    probs = np.zeros(te.sum(), dtype=np.float64)
    for m in range(n_members):
        bg_sel = rng.choice(bg, size=len(pres), replace=False)
        idx = np.concatenate([pres, bg_sel])
        clf = TabPFNClassifier(model_path=ckpt, device="cuda", n_estimators=1,
                               random_state=100 + m)
        clf.fit(X[tr][idx], y[tr][idx])
        p = clf.predict_proba(X[te])
        probs += p[:, 1]
        del clf
        gc.collect()
        torch.cuda.empty_cache()
    probs /= n_members
    return roc_auc_score(y[te], probs)


if __name__ == "__main__":
    import shutil
    mode = sys.argv[1]  # "all" or "loo"
    ckpt_dir = os.path.join(ROOT, "finetunes", "ft_" + mode)
    files = sorted(glob.glob(os.path.join(ckpt_dir, "*.pth")))
    curves = {}
    for f in files:
        base = os.path.basename(f)
        tmp = os.path.join("/tmp", "ep_" + base.replace(".pth", ".ckpt"))
        shutil.copy(f, tmp)
        print("evaluating", base, flush=True)
        try:
            aucs = {}
            for sp in ("albopictus", "aegypti"):
                aucs[sp] = quick_eval(sp, tmp)
            curves[base] = aucs
            print(base, aucs, flush=True)
        except Exception as e:
            print(base, "FAILED", repr(e)[:200], flush=True)
            curves[base] = {"error": repr(e)[:200]}
        finally:
            os.remove(tmp)
    with open(os.path.join(OUT, "epoch_curves_ft_%s.json" % mode), "w") as fh:
        json.dump(curves, fh, indent=2)
    print("EPOCH CURVES", mode, "DONE", flush=True)

