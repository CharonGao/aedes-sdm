import gc, json, os, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import torch

import tabpfn.finetuning.data_util as du
from tabpfn.constants import ModelVersion
from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier

ROOT = os.path.expanduser("~/aedes-sdm")
PREP = os.environ.get("PREP_DIR", os.path.join(ROOT, "prepared2"))
FT_ROOT = os.path.join(ROOT, "finetunes")
V3_CKPT = os.path.join(ROOT, "weights/v3/tabpfn-v3-classifier-v3_default.ckpt")

# ---- globals consumed by the species-aware chunk patch ----
_SPEC = None
_LONS = None
_LATS = None
_TASKS_PER_SPECIES = 8   # augmented copies per species per epoch


def _augment(Xs, ys, lons, lats, rng):
    n = Xs.shape[0]
    # 1) drop predictors
    if Xs.shape[1] > 3 and rng.random() < 0.35:
        ndrop = int(rng.integers(1, Xs.shape[1] - 2))
        keep = np.sort(rng.choice(Xs.shape[1], size=Xs.shape[1] - ndrop, replace=False))
        Xs = Xs[:, keep]
    # 2) add noise predictors
    if rng.random() < 0.30:
        nadd = int(rng.integers(1, 4))
        Xs = np.concatenate([Xs, rng.standard_normal((n, nadd)).astype(np.float32)], axis=1)
    # 3) resample prevalence
    if rng.random() < 0.35:
        pres = np.where(ys == 1)[0]
        bg = np.where(ys == 0)[0]
        kp = float(rng.uniform(0.4, 1.0))
        kb = float(rng.uniform(0.5, 1.0))
        sel = np.concatenate([
            rng.choice(pres, size=max(5, int(len(pres) * kp)), replace=False),
            rng.choice(bg, size=max(5, int(len(bg) * kb)), replace=False)])
        Xs, ys = Xs[sel], ys[sel]
        lons, lats = lons[sel], lats[sel]
        n = Xs.shape[0]
    # 4) jitter
    if rng.random() < 0.40:
        std = Xs.std(axis=0, keepdims=True) + 1e-6
        Xs = Xs + rng.normal(0.0, 0.1, size=Xs.shape).astype(np.float32) * std
    # 5) blank spatial blocks
    if n > 4 and rng.random() < 0.25:
        lon_range = lons.max() - lons.min() + 1e-9
        side = float(rng.uniform(0.08, 0.25)) * lon_range
        nblocks = max(2, int(lon_range / side))
        blocks = np.floor((lons - lons.min()) / side).astype(np.int64) % nblocks
        drop_frac = float(rng.uniform(0.05, 0.25))
        ndrop = max(1, int(nblocks * drop_frac))
        drop_blocks = set(rng.choice(nblocks, size=ndrop, replace=False).tolist())
        keep = np.array([b not in drop_blocks for b in blocks])
        if keep.sum() >= 10:
            Xs, ys = Xs[keep], ys[keep]
            lons, lats = lons[keep], lats[keep]
            n = Xs.shape[0]
    # 6) subsample rows
    if rng.random() < 0.35:
        frac = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        sel = rng.choice(n, size=max(40, min(n, int(n * frac))), replace=False)
        Xs, ys = Xs[sel], ys[sel]
        lons, lats = lons[sel], lats[sel]
    return Xs, ys


def _species_chunk(X, y, *, max_chunk_size, equal_split_size, seed,
                   min_chunk_size=2000, task=None, shuffle=True):
    """Replacement for shuffle_and_chunk_data: one task per species, augmented."""
    X = np.asarray(X)
    y = np.asarray(y)
    Xs_out, ys_out = [], []
    for s in sorted(set(_SPEC.tolist())):
        m = _SPEC == s
        Xs_, ys_ = X[m], y[m]
        lons_, lats_ = _LONS[m], _LATS[m]
        for copy in range(_TASKS_PER_SPECIES):
            rng = np.random.default_rng(seed + int(s) * 1000 + copy)
            Xa, ya = _augment(Xs_, ys_, lons_, lats_, rng)
            pres = np.where(ya == 1)[0]
            bg = np.where(ya == 0)[0]
            n_each = max(4, max_chunk_size // 2)
            if len(pres) == 0 or len(bg) == 0:
                continue
            pres_sel = rng.choice(pres, size=min(n_each, len(pres)), replace=False)
            bg_sel = rng.choice(bg, size=min(n_each, len(bg)), replace=False)
            idx = np.concatenate([pres_sel, bg_sel])
            Xs_out.append(Xa[idx].astype(np.float32))
            ys_out.append(ya[idx].astype(np.int64))
    return Xs_out, ys_out


def build_pool(species_subset):
    parts_X, parts_y, parts_spec, parts_lon, parts_lat = [], [], [], [], []
    for si, short in enumerate(species_subset):
        d = np.load(os.path.join(PREP, short + "_modeling.npz"))
        parts_X.append(d["X"])
        parts_y.append(d["y"])
        parts_spec.append(np.full(len(d["y"]), si, dtype=np.int64))
        parts_lon.append(d["lons"])
        parts_lat.append(d["lats"])
    X = np.vstack(parts_X)
    y = np.concatenate(parts_y)
    return X, y, np.concatenate(parts_spec), np.concatenate(parts_lon), np.concatenate(parts_lat)


ALL_SPECIES = ["albopictus", "aegypti", "cpipiens", "avexans", "ajaponicus",
               "cquinque", "cannulata", "pferox", "cperturbans", "atriseriatus"]
LOO_SPECIES = [s for s in ALL_SPECIES if s not in ("albopictus", "aegypti")]
SMOKE_SPECIES = ["albopictus", "aegypti"]


def run(mode, epochs=40, k_per_species=8):
    global _SPEC, _LONS, _LATS, _TASKS_PER_SPECIES
    _TASKS_PER_SPECIES = k_per_species
    species = (ALL_SPECIES if mode == "all" else
               (LOO_SPECIES if mode == "loo" else SMOKE_SPECIES))
    X, y, spec, lons, lats = build_pool(species)
    _SPEC, _LONS, _LATS = spec, lons, lats
    out_dir = Path(os.path.join(FT_ROOT, "ft_" + mode))
    out_dir.mkdir(parents=True, exist_ok=True)

    du.shuffle_and_chunk_data = _species_chunk

    ft = FinetunedTabPFNClassifier(
        device="cuda",
        model_version=ModelVersion.V3,
        extra_classifier_kwargs={"model_path": V3_CKPT},
        epochs=epochs,
        learning_rate=2e-6,
        weight_decay=0.01,
        validation_split_ratio=None,
        early_stopping=False,
        n_finetune_ctx_plus_query_samples=3000,
        finetune_ctx_query_split_ratio=0.5,
        n_estimators_finetune=4,
        n_estimators_validation=4,
        n_estimators_final_inference=4,
        use_activation_checkpointing=True,
        use_lr_scheduler=True,
        lr_warmup_only=False,
        save_checkpoint_interval=5,
        random_state=32639,
    )
    t0 = time.time()
    ft.fit(X, y, output_dir=out_dir)
    print("finetune", mode, "wall seconds:", time.time() - t0, flush=True)

    # export finetuned weights as a loadable ckpt
    sd = ft.finetuned_estimator_.model_.state_dict()
    orig = torch.load(V3_CKPT, map_location="cpu", weights_only=False)
    new = dict(orig)
    new["state_dict"] = {k: v.detach().cpu() for k, v in sd.items()}
    ckpt_path = os.path.join(FT_ROOT, "ft_%s.ckpt" % mode)
    torch.save(new, ckpt_path)
    print("saved finetuned ckpt:", ckpt_path, flush=True)
    print("FINETUNE", mode, "DONE", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    run(mode, epochs=ep)

