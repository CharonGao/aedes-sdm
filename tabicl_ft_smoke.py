import time, warnings
warnings.filterwarnings("ignore")
import numpy as np

from tabicl import FinetunedTabICLClassifier

rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 10)).astype(np.float32)
y = ((X[:, 0] + X[:, 1]) > 0).astype(np.int64)
val = np.arange(0, 2000, 10)

t0 = time.time()
clf = FinetunedTabICLClassifier(device="cuda", epochs=3, early_stopping=True,
                                patience=3, eval_metric="roc_auc",
                                random_state=0, verbose=False)
clf.fit(X[np.arange(1800)], y[np.arange(1800)],
        X_val=X[val], y_val=y[val])
dt = time.time() - t0
print("fit seconds:", dt)
p = clf.predict_proba(X[:100])
print("pred shape:", p.shape)
print("TABICL FT SMOKE DONE")

