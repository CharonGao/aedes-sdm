import glob, json, os
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.expanduser("~/aedes-sdm")
RES = os.path.join(ROOT, "results")
MAPS = os.path.join(RES, "maps")
REP = os.path.join(RES, "report")
os.makedirs(REP, exist_ok=True)

SPECIES = {"albopictus": "Aedes albopictus", "aegypti": "Aedes aegypti"}


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def collect():
    out = {}
    for short, name in SPECIES.items():
        models = {}
        j = load_json(os.path.join(RES, short + "_tabpfn.json"))
        if j:
            models["TabPFN zero-shot"] = j.get("zero_shot")
            models["TabPFN fine-tuned"] = j.get("fine_tuned")
        j = load_json(os.path.join(RES, short + "_tabicl.json"))
        if j:
            models["TabICL zero-shot"] = j.get("zero_shot")
            models["TabICL fine-tuned"] = j.get("fine_tuned")
        j = load_json(os.path.join(RES, short + "_baselines.json"))
        if j:
            for row in j:
                if "model" in row and "error" not in row:
                    models[row["model"]] = row
        ms = load_json(os.path.join(MAPS, short + "_map_stats.json")) or {}
        out[short] = dict(name=name, models=models, maps=ms)
    return out


def write_md(data):
    lines = ["# Suitability Modeling of Aedes albopictus / Aedes aegypti",
             "### Fine-tuning Tabular Foundation Models (TabPFN v2, TabICL) vs classical SDM baselines",
             "",
             "## 1. Data & Methods",
             "- Occurrences: GBIF + iNaturalist research-grade records (1970+, georeferenced,",
             "  positional accuracy <= 10 km), spatially thinned to 0.1 deg.",
             "- Environment: WorldClim 2.1 (5 arc-min) bio1-19 + elevation (20 features).",
             "- Modeling set per species: up to 4000 presences + 8000 background points",
             "  sampled uniformly over global land.",
             "- Validation: 5-fold spatial block cross-validation (5-degree blocks, GroupKFold).",
             "  Metrics: ROC-AUC and maxTSS (threshold maximizing sensitivity+specificity-1).",
             "",
             "## 2. Cross-validation results",
             ""]
    for short, d in data.items():
        lines.append("### %s (n_pres=%d)" % (d["name"], d.get("n_pres", 0)))
        lines.append("")
        lines.append("| Model | AUC (mean +- std) | maxTSS (mean +- std) | thr | sec |")
        lines.append("|---|---|---|---|---|")
        for m, v in d["models"].items():
            if v is None:
                lines.append("| %s | - | - | - | - |" % m)
                continue
            if "error" in v:
                lines.append("| %s | ERROR | - | - | - |" % m)
                continue
            lines.append("| %s | %.4f +- %.4f | %.4f +- %.4f | %.3f | %.0f |" % (
                m, v.get("auc_mean", float("nan")), v.get("auc_std", float("nan")),
                v.get("tss_mean", float("nan")), v.get("tss_std", float("nan")),
                v.get("thr_mean", 0.5), v.get("seconds", 0)))
        lines.append("")
    lines.append("## 3. Global projection stats (0.25 deg grid)")
    lines.append("")
    for short, d in data.items():
        lines.append("### %s" % d["name"])
        lines.append("")
        lines.append("| Model | Suitable area (%) | Mean proba |")
        lines.append("|---|---|---|")
        for m, v in d["maps"].items():
            if "error" in v:
                lines.append("| %s | ERROR | - |" % m)
            else:
                lines.append("| %s | %.2f | %.3f |" % (m, v.get("suitable_pct", float("nan")),
                                                       v.get("mean_proba", float("nan"))))
        lines.append("")
    with open(os.path.join(REP, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("summary.md written")


def bar_chart(data):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric, key in zip(axes, ["AUC", "maxTSS"], ["auc_mean", "tss_mean"]):
        labels, means, stds = [], [], []
        for short, d in data.items():
            for m, v in d["models"].items():
                if v and "error" not in v and key in v:
                    labels.append("%s / %s" % (d["name"].split()[1], m))
                    means.append(v[key])
                    stds.append(v.get(key.replace("_mean", "_std"), 0))
        y = np.arange(len(labels))[::-1]
        ax.barh(y, means, xerr=stds, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel(metric)
        ax.set_title("Spatial block-CV %s" % metric)
        ax.set_xlim(0.8, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(REP, "metrics_comparison.png"), dpi=120)
    plt.close(fig)
    print("metrics_comparison.png written")


def map_collage(data):
    order = ["tabpfn_zero", "tabpfn_ft", "tabicl_zero", "tabicl_ft", "lgbm", "maxent"]
    titles = ["TabPFN v2 zero-shot", "TabPFN v2 fine-tuned", "TabICL zero-shot",
              "TabICL fine-tuned", "LightGBM", "MaxEnt"]
    for short, d in data.items():
        paths = [os.path.join(MAPS, short + "_" + k + ".png") for k in order]
        have = [(p, t) for p, t in zip(paths, titles) if os.path.exists(p)]
        if not have:
            continue
        ncols = 3
        nrows = (len(have) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6.2, nrows * 3.1))
        axes = np.atleast_1d(axes).ravel()
        for i, (p, t) in enumerate(have):
            img = plt.imread(p)
            axes[i].imshow(img)
            axes[i].axis("off")
            axes[i].set_title(t, fontsize=11)
        for j in range(len(have), len(axes)):
            axes[j].axis("off")
        fig.suptitle(d["name"] + " - global suitability (0.25 deg)", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(REP, short + "_maps.png"), dpi=110)
        plt.close(fig)
        print(short, "collage written")


if __name__ == "__main__":
    data = collect()
    write_md(data)
    bar_chart(data)
    map_collage(data)
    print("REPORT DONE")

