import os, sys, time, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = os.path.expanduser("~/aedes-sdm")
PREP = os.path.join(ROOT, "prepared2")
OUT = os.path.join(ROOT, "results3")
os.makedirs(OUT, exist_ok=True)

ALL_SPECIES = ["albopictus", "aegypti", "cpipiens", "avexans", "ajaponicus",
               "cquinque", "cannulata", "pferox", "cperturbans", "atriseriatus"]


def max_tss(y, p):
    best, bt = -1.0, 0.5
    for t in np.linspace(0.02, 0.98, 193):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tss = (tp / max(tp + fn, 1)) + (tn / max(tn + fp, 1)) - 1.0
        if tss > best:
            best, bt = tss, t
    return best, bt


# ---------------- DeepSDM (SAGE benchmark settings) ----------------
class DeepSDM(nn.Module):
    """Residual MLP: 8 blocks x 1024 units, dropout 0.1, one logit per species."""

    def __init__(self, d, S, hidden=1024, blocks=8, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d + S, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for _ in range(blocks)])
        self.head = nn.Linear(hidden, S)

    def forward(self, X, spec):
        h = self.in_proj(torch.cat([X, spec], dim=1))
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


# ---------------- MaskSDM (FT-Transformer style, masked predictor training) ----------------
class MaskSDM(nn.Module):
    """Tokens: species embedding + one token per variable; 7 blocks, d=192, 8 heads,
    dropout 0.1, avg-pool over variable tokens; random variable masking in training."""

    def __init__(self, d, S, token_dim=192, blocks=7, heads=8, dropout=0.1):
        super().__init__()
        self.spec_emb = nn.Embedding(S, token_dim)
        self.var_proj = nn.Linear(1, token_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(d_model=token_dim, nhead=heads,
                                           dim_feedforward=token_dim * 2,
                                           dropout=dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=blocks)
        self.head = nn.Linear(token_dim, 1)
        self.d = d

    def forward(self, X, spec, mask=None):
        vt = self.var_proj(X.unsqueeze(-1))            # (n, d, token_dim)
        if mask is not None:
            m = mask.unsqueeze(-1).float()
            vt = vt * (1 - m) + self.mask_token * m
        st = self.spec_emb(spec).unsqueeze(1)          # (n, 1, token_dim)
        toks = torch.cat([st, vt], dim=1)              # (n, 1+d, token_dim)
        out = self.encoder(toks)
        h = out[:, 0]                                  # species-token output
        return self.head(h).squeeze(-1)


def load_pool():
    d = np.load(os.path.join(PREP, "pooled.npz"))
    return d["X"], d["y"], d["species"], d["folds"], d["rhold"]


def standardize_fit(Xtr):
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    return mu, sd


def train_deepsdm(device="cuda", max_epochs=100, patience=10, lr=1e-4, wd=1e-4):
    X, y, spec, folds, rhold = load_pool()
    S = len(ALL_SPECIES)
    n_feat = X.shape[1]
    model = DeepSDM(n_feat, S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()

    results = {}
    # per fold: train on all species' train-fold rows, test on each species' test-fold rows
    for k in range(5):
        tr = folds != k
        te = folds == k
        # subsample presences to 1000 per species (SAGE setting)
        tr_idx = []
        for s in range(S):
            m = tr & (spec == s)
            idx = np.where(m)[0]
            pres = idx[y[idx] == 1]
            bg = idx[y[idx] == 0]
            rng = np.random.default_rng(0)
            if len(pres) > 1000:
                pres = rng.choice(pres, size=1000, replace=False)
            tr_idx.append(np.concatenate([pres, bg]))
        tr_idx = np.concatenate(tr_idx)
        rng2 = np.random.default_rng(1)
        val = rng2.choice(tr_idx, size=max(100, len(tr_idx) // 10), replace=False)
        trm = np.setdiff1d(tr_idx, val)

        mu, sd = standardize_fit(X[trm])
        Xtr_t = torch.tensor((X[trm] - mu) / sd, dtype=torch.float32, device=device)
        ytr_t = torch.tensor(y[trm], dtype=torch.float32, device=device)
        str_t = torch.tensor(spec[trm], dtype=torch.long, device=device)
        Xval_t = torch.tensor((X[val] - mu) / sd, dtype=torch.float32, device=device)
        yval_t = torch.tensor(y[val], dtype=torch.float32, device=device)
        sval_t = torch.tensor(spec[val], dtype=torch.long, device=device)
        onehot = torch.nn.functional.one_hot

        best_auc, best_state, bad = -1.0, None, 0
        for ep in range(max_epochs):
            model.train()
            perm = torch.randperm(len(trm), device=device)
            for b in range(0, len(trm), 256):
                bi = perm[b:b + 256]
                logits = model(Xtr_t[bi], onehot(str_t[bi], S).float())
                logits = logits.gather(1, str_t[bi].unsqueeze(1)).squeeze(1)
                loss = loss_fn(logits, ytr_t[bi])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(Xval_t, onehot(sval_t, S).float())
                                   .gather(1, sval_t.unsqueeze(1)).squeeze(1)).cpu().numpy()
            vauc = roc_auc_score(yval_t.cpu().numpy(), vp)
            if vauc > best_auc + 1e-4:
                best_auc, bad = vauc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        model.eval()

        for short_i, short in enumerate(ALL_SPECIES):
            m = te & (spec == short_i)
            if m.sum() == 0:
                continue
            Xte_t = torch.tensor((X[m] - mu) / sd, dtype=torch.float32, device=device)
            ste_t = torch.tensor(spec[m], dtype=torch.long, device=device)
            with torch.no_grad():
                p = torch.sigmoid(model(Xte_t, onehot(ste_t, S).float())[:, short_i]).cpu().numpy()
            auc = roc_auc_score(y[m], p)
            tss, thr = max_tss(y[m], p)
            results.setdefault(short, dict(auc=[], tss=[], thr=[]))
            results[short]["auc"].append(float(auc))
            results[short]["tss"].append(float(tss))
            results[short]["thr"].append(float(thr))
        print("deepsdm fold", k, "val auc %.4f" % best_auc, flush=True)

    for short, v in results.items():
        v["auc_mean"] = float(np.mean(v["auc"]))
        v["tss_mean"] = float(np.mean(v["tss"]))
        v["thr_mean"] = float(np.mean(v["thr"]))
    with open(os.path.join(OUT, "deepsdm.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("DEEPSDM DONE", flush=True)


def train_masksdm(device="cuda", max_epochs=100, patience=10, lr=3e-4, wd=1e-4,
                  mask_frac=0.25):
    X, y, spec, folds, rhold = load_pool()
    S = len(ALL_SPECIES)
    n_feat = X.shape[1]
    model = MaskSDM(n_feat, S).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    onehot = torch.nn.functional.one_hot
    rng_mask = np.random.default_rng(7)

    results = {}
    for k in range(5):
        tr = folds != k
        te = folds == k
        tr_idx = []
        for s in range(S):
            m = tr & (spec == s)
            idx = np.where(m)[0]
            pres = idx[y[idx] == 1]
            bg = idx[y[idx] == 0]
            rng = np.random.default_rng(0)
            if len(pres) > 1500:
                pres = rng.choice(pres, size=1500, replace=False)
            tr_idx.append(np.concatenate([pres, bg]))
        tr_idx = np.concatenate(tr_idx)
        rng2 = np.random.default_rng(1)
        val = rng2.choice(tr_idx, size=max(100, len(tr_idx) // 10), replace=False)
        trm = np.setdiff1d(tr_idx, val)

        mu, sd = standardize_fit(X[trm])
        Xtr_t = torch.tensor((X[trm] - mu) / sd, dtype=torch.float32, device=device)
        ytr_t = torch.tensor(y[trm], dtype=torch.float32, device=device)
        str_t = torch.tensor(spec[trm], dtype=torch.long, device=device)
        Xval_t = torch.tensor((X[val] - mu) / sd, dtype=torch.float32, device=device)
        yval_t = torch.tensor(y[val], dtype=torch.float32, device=device)
        sval_t = torch.tensor(spec[val], dtype=torch.long, device=device)

        best_auc, best_state, bad = -1.0, None, 0
        for ep in range(max_epochs):
            model.train()
            perm = torch.randperm(len(trm), device=device)
            for b in range(0, len(trm), 256):
                bi = perm[b:b + 256]
                mask = torch.from_numpy(
                    (rng_mask.random((len(bi), n_feat)) < mask_frac)).float().to(device)
                logits = model(Xtr_t[bi], str_t[bi], mask=mask)
                loss = loss_fn(logits, ytr_t[bi])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(Xval_t, sval_t)).cpu().numpy()
            vauc = roc_auc_score(yval_t.cpu().numpy(), vp)
            if vauc > best_auc + 1e-4:
                best_auc, bad = vauc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        model.eval()

        for short_i, short in enumerate(ALL_SPECIES):
            m = te & (spec == short_i)
            if m.sum() == 0:
                continue
            Xte_t = torch.tensor((X[m] - mu) / sd, dtype=torch.float32, device=device)
            ste_t = torch.tensor(spec[m], dtype=torch.long, device=device)
            with torch.no_grad():
                p = torch.sigmoid(model(Xte_t, ste_t)).cpu().numpy()
            auc = roc_auc_score(y[m], p)
            tss, thr = max_tss(y[m], p)
            results.setdefault(short, dict(auc=[], tss=[], thr=[]))
            results[short]["auc"].append(float(auc))
            results[short]["tss"].append(float(tss))
            results[short]["thr"].append(float(thr))
        print("masksdm fold", k, "val auc %.4f" % best_auc, flush=True)

    for short, v in results.items():
        v["auc_mean"] = float(np.mean(v["auc"]))
        v["tss_mean"] = float(np.mean(v["tss"]))
        v["thr_mean"] = float(np.mean(v["thr"]))
    with open(os.path.join(OUT, "masksdm.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("MASKSDM DONE", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    if which in ("deepsdm", "both"):
        train_deepsdm(device=dev)
    if which in ("masksdm", "both"):
        train_masksdm(device=dev)

