import os
import inspect
import numpy as np
from tabpfn import TabPFNClassifier

X = np.random.RandomState(0).randn(100, 5)
y = (X[:, 0] > 0).astype(int)
clf = TabPFNClassifier(
    model_path=os.path.expanduser("~/aedes-sdm/weights/v3/tabpfn-v3-classifier-v3_default.ckpt"),
    device="cuda", n_estimators=1)
clf.fit(X, y)
print("has model_:", hasattr(clf, "model_"))
m = clf.model_
print("model type:", type(m))
print("model forward:", inspect.signature(m.forward))
attrs = [a for a in dir(m) if not a.startswith("_")]
print("public attrs:", attrs[:40])
# try to find blocks with attention
import torch
for name, mod in m.named_modules():
    if "atten" in name.lower() or "block" in name.lower() or "layer" in name.lower():
        print("module:", name, type(mod).__name__)
    if "head" in name.lower():
        print("module:", name, type(mod).__name__)
print("V3 INTROSPECT DONE")

