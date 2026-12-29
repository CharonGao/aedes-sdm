import os
import numpy as np
from tabpfn import TabPFNClassifier

X = np.random.RandomState(0).randn(300, 8)
y = (X[:, 0] + X[:, 1] > 0).astype(int)
clf = TabPFNClassifier(
    model_path=os.path.expanduser("~/aedes-sdm/weights/v3/tabpfn-v3-classifier-v3_default.ckpt"),
    device="cuda", n_estimators=2)
clf.fit(X, y)
print("V3 local-ckpt cuda ok:", clf.predict(X[:4]))
import torch
print("peak gpu MB:", torch.cuda.max_memory_allocated() // (1024 * 1024))
print("V3 SMOKE DONE")

