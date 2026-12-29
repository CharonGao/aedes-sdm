import glob, json, os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/aedes-sdm")
RES = os.path.join(ROOT, "results3")
REP = os.path.join(RES, "report")
os.makedirs(REP, exist_ok=True)

SPECIES = [("albopictus", "Aedes albopictus"), ("aegypti", "Aedes aegypti"),
           ("cpipiens", "Culex pipiens"), ("avexans", "Aedes vexans"),
           ("ajaponicus", "Aedes japonicus"), ("cquinque", "Culex quinquefasciatus"),
           ("cannulata", "Culiseta annulata"), ("pferox", "Psorophora ferox"),
           ("cperturbans", "Coquillettidia perturbans"), ("atriseriatus", "Aedes triseriatus")]

MODELS = [
    ("tabpfn3", "TabPFN-3 default"),
    ("tabpfn3ft_all", "TabPFN-3 FT(all)"),
    ("tabpfn3ft_loo", "TabPFN-3 FT(loo)"),
    ("deepsdm", "DeepSDM"),
    ("masksdm", "MaskSDM"),
]

BASELINE_MAP = {"albopictus": "albopictus_baselines.json", "aegypti": "aegypti_baselines.json"}
OLD_RES = os.path.join(ROOT, "results")


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def collect():
    rows = []
    for short, name in SPECIES:
        for key, label in MODELS:
            if key in ("deepsdm", "masksdm"):
                j = load_json(os.path.join(RES, key + ".json"))
                v = (j or {}).get(short)
                if v is None:
                    continue
                rows.append(dict(species=short, name=name, model=label,
                                 auc=v.get("auc_mean"), aucs=v.get("auc"),
                                 tss=v.get("tss_mean")))
            else:
                j = load_json(os.path.join(RES, short + "_" + key + ".json"))
                if j is None:
                    continue
                b = j.get("block", {})
                rows.append(dict(species=short, name=name, model=label,
                                 auc=b.get("auc_mean"), aucs=b.get("auc"),
                                 tss=b.get("tss_mean"),
                                 rand_auc=(j.get("random") or {}).get("auc")))
        bf = BASELINE_MAP.get(short)
        if bf:
            j = load_json(os.path.join(OLD_RES, bf))
            if j:
                for row in j:
                    if "error" in row:
                        continue
                    rows.append(dict(species=short, name=name,
                                     model=row["model"] + " (v1)", auc=row.get("auc_mean"),
                                     aucs=None, tss=row.get("tss_mean")))
    return rows


def write_md(rows):
    lines = ["# Aedes SDM experiment v3: TabPFN-3 / DeepSDM / MaskSDM",
             "",
             "## 1. Models and settings",
             "- TabPFN-3: local weights (ModelScope mirror of Prior-Labs/tabpfn_3, default",
             "  classifier ckpt); scored as a 16-member balanced ensemble (each member = all",
             "  presences + equal random background), following Dinnage & Warren 2026.",
             "- TabPFN-3 fine-tuning: paper-style recipe - one task per species per epoch",
             "  (context = balanced <=1500 presence-background rows with 6 augmentations;",
             "  query = remaining rows of the same species; targets = presence/background labels),",
             "  40 epochs, lr 2e-6 warmup+cosine, AdamW, 4 estimators, seed 32639.",
             "  FT(all): 10 species; FT(loo): 8 species, Aedes pair held out.",
             "  NOTE: no independent survey labels exist here, so targets are presence/background",
             "  (the paper's hold-out-target control, S25); see interpretation in section 3.",
             "- DeepSDM: reimplemented per SAGE settings - 8x1024 residual blocks, dropout 0.1,",
             "  one output head per species, presences subsampled to 1000/species,",
             "  AdamW 1e-4, early stopping.",
             "- MaskSDM: reimplemented per Zbinden et al. - FT-Transformer style (7 blocks,",
             "  192-dim tokens, 8 heads, dropout 0.1), species token + per-variable tokens,",
             "  25% random variable masking during training, weighted BCE.",
             "- Evaluation: 5-fold 5-degree spatial block CV (same folds as v1) + 20% random hold-out.",
             "",
             "## 2. 5-fold spatial block CV (ROC-AUC, mean +- std over folds)",
             ""]
    for short, name in SPECIES:
        rr = [r for r in rows if r["species"] == short]
        if not rr:
            continue
        lines.append("### %s" % name)
        lines.append("")
        lines.append("| Model | AUC | maxTSS | random-holdout AUC |")
        lines.append("|---|---|---|---|")
        for r in rr:
            aucs = r.get("aucs")
            if aucs:
                auc_txt = "%.4f +- %.4f" % (r["auc"], np.std(aucs))
            else:
                auc_txt = "%.4f" % r["auc"] if r["auc"] is not None else "-"
            tss_txt = "%.3f" % r["tss"] if r.get("tss") is not None else "-"
            rand_txt = "%.4f" % r["rand_auc"] if r.get("rand_auc") is not None else "-"
            lines.append("| %s | %s | %s | %s |" % (r["model"], auc_txt, tss_txt, rand_txt))
        lines.append("")
    lines.append("## 3. Interpretation (diagnostics)")
    lines.append("")
    lines.append("Per-model spatial drop, calibration, effort dependence and attention-vote")
    lines.append("metrics are in results3/{species}_diagnostics.json; epoch curves in")
    lines.append("results3/epoch_curves_*.json. See the interpretation write-up.")
    with open(os.path.join(REP, "summary3.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("summary3.md written")


def bar_chart(rows):
    two = [r for r in rows if r["species"] in ("albopictus", "aegypti")]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels, means, stds = [], [], []
    for r in two:
        labels.append("%s / %s" % (r["name"].split()[1], r["model"]))
        means.append(r["auc"] or 0)
        stds.append(np.std(r["aucs"]) if r.get("aucs") else 0)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, means, xerr=stds, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("ROC-AUC (spatial block CV)")
    ax.set_title("Two Aedes species: upgraded model comparison")
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "upgrade_comparison.png"), dpi=120)
    plt.close(fig)
    print("upgrade_comparison.png written")


if __name__ == "__main__":
    rows = collect()
    write_md(rows)
    bar_chart(rows)
    print("REPORT3 DONE")

