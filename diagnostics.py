import gc, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

from tabpfn import TabPFNClassifier

ROOT = os.path.expanduser("~/aedes-sdm")
PREP = os.path.join(ROOT, "prepared2")
OUT = os.path.join(ROOT, "results3")
V3_CKPT = os.path.join(ROOT, "weights/v3/tabpfn-v3-classifier-v3_default.ckpt")
FT_ALL = os.path.join(ROOT, "finetunes/ft_all.ckpt")
FT_LOO = os.path.join(ROOT, "finetunes/ft_loo.ckpt")


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def auc(y, p):
    try:
        return roc_auc_score(y, p)
    except Exception:
        return np.nan


def effort_metrics(y, p, effort):
    """effort-to-truth ratio and plain effort slope on logit predictions."""
    le = np.log1p(effort)
    X = np.column_stack([y, le])
    lr = LinearRegression().fit(X, logit(p))
    ratio = lr.coef_[0] / (lr.coef_[1] + 1e-12)
    lr2 = LinearRegression().fit(le.reshape(-1, 1), logit(p))
    slope = lr2.coef_[0]
    return float(ratio), float(slope)


def calibration(y, p):
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(logit(p).reshape(-1, 1), y)
    slope = lr.coef_[0][0]
    return float(slope), float(abs(slope - 1))


def analyze_preds(short, tag):
    d = np.load(os.path.join(OUT, short + "_" + tag + "_preds.npz"))
    y = d["y"]
    effort = d["effort"]
    bp = d["block_pred"]
    fp = d["full_pred"]
    rp = d["rand_pred"]
    rhold = d["rhold"]
    out = {}
    out["block_auc"] = auc(y, bp)
    out["full_auc"] = auc(y, fp)
    out["spatial_drop"] = out["full_auc"] - out["block_auc"]
    out["random_auc"] = auc(y[rhold], rp[rhold])
    cal_slope, cal_dev = calibration(y, bp)
    out["cal_slope"] = cal_slope
    out["cal_dev"] = cal_dev
    ratio, slope = effort_metrics(y, bp, effort)
    out["effort_truth_ratio"] = ratio
    out["effort_slope"] = slope
    out["near_sensitivity"] = float(np.mean(np.abs(fp - bp)))
    # effort dependence on background rows only (unsurveyed analog)
    bg = y == 0
    lr2 = LinearRegression().fit(np.log1p(effort[bg]).reshape(-1, 1), logit(fp[bg]))
    out["bg_effort_slope"] = float(lr2.coef_[0])
    out["bg_effort_corr"] = float(np.corrcoef(np.log1p(effort[bg]), fp[bg])[0, 1])
    return out


def attention_vote(short, ckpt, tag, n_sample=400, seed=0):
    """Paper-style vote analysis: effective voters, vote within 50 km,
    vote-weighted vs plain mean log effort of context rows."""
    d = np.load(os.path.join(PREP, short + "_modeling.npz"))
    X, y, lons, lats, effort = d["X"], d["y"], d["lons"], d["lats"], d["effort"]
    rng = np.random.default_rng(seed)
    qidx = rng.choice(len(y), size=min(n_sample, len(y)), replace=False)
    clf = TabPFNClassifier(model_path=ckpt, device="cuda", n_estimators=1, random_state=0)
    clf.fit(X, y)
    W = clf.get_attention_readout(X[qidx], layer="decoder")  # (nq, nctx)
    W = np.clip(W, 1e-12, None)
    # effective voters = exp(entropy)
    ent = -(W * np.log(W)).sum(axis=1)
    eff_voters = np.exp(ent)
    # vote share within 50 km
    dlon = np.abs(lons[qidx][:, None] - lons[None, :])
    dlat = np.abs(lats[qidx][:, None] - lats[None, :])
    near = (dlon < 0.6) & (dlat < 0.5)  # ~50 km
    share50 = (W * near).sum(axis=1)
    # vote-weighted minus plain mean log effort
    le = np.log1p(effort)
    vote_le = (W * le[None, :]).sum(axis=1)
    plain_le = le.mean()
    out = dict(
        eff_voters_median=float(np.median(eff_voters)),
        share50_median=float(np.median(share50)),
        vote_weighted_effort_bias=float(np.median(vote_le - plain_le)),
    )
    del clf
    gc.collect()
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    short = sys.argv[1] if len(sys.argv) > 1 else "albopictus"
    report = {}
    for tag, ckpt in [("tabpfn3", V3_CKPT), ("tabpfn3ft_all", FT_ALL), ("tabpfn3ft_loo", FT_LOO)]:
        if not os.path.exists(ckpt):
            print("skip", tag, "no ckpt", flush=True)
            continue
        r = analyze_preds(short, tag)
        try:
            r["vote"] = attention_vote(short, ckpt, tag)
        except Exception as e:
            r["vote"] = {"error": repr(e)[:200]}
        report[tag] = r
        print(tag, json.dumps(r)[:400], flush=True)
    with open(os.path.join(OUT, short + "_diagnostics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(short, "DIAGNOSTICS DONE", flush=True)

