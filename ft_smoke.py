import time, warnings
warnings.filterwarnings("ignore")
import numpy as np

from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier

rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 10)).astype(np.float32)
y = ((X[:, 0] + X[:, 1]) > 0).astype(np.int64)

t0 = time.time()
clf = FinetunedTabPFNClassifier(
    device="cuda", model_version="v2", epochs=3, learning_rate=1e-5,
    lr_warmup_only=True, eval_metric="roc_auc", early_stopping=True,
    early_stopping_patience=3, n_finetune_ctx_plus_query_samples=2000,
    n_estimators_finetune=2, n_estimators_validation=2,
    n_estimators_final_inference=2, use_activation_checkpointing=True,
    time_limit=600, random_state=0)
clf.fit(X, y)
dt = time.time() - t0
print("fit seconds:", dt)
p = clf.predict_proba(X[:100])
print("pred shape:", p.shape)
print("FT SMOKE DONE")

