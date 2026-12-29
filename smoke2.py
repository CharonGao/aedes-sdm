import numpy as np
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

X = np.random.RandomState(0).randn(200, 6)
y = (X[:, 0] + X[:, 1] > 0).astype(int)

try:
    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cuda", n_estimators=2)
    print("created via create_default_for_version")
except Exception as e:
    print("create_default_for_version failed:", repr(e))
    clf = TabPFNClassifier(model_path="Prior-Labs/TabPFN-v2-clf", device="cuda", n_estimators=2)
    print("created via model_path")
clf.fit(X, y)
print("tabpfn v2 zero-shot cuda ok:", clf.predict(X[:4]))

from tabicl import TabICLClassifier
c2 = TabICLClassifier(device="cuda")
c2.fit(X, y)
print("tabicl zero-shot cuda ok:", c2.predict(X[:4]))

import torch
print("gpu mem used MB:", torch.cuda.max_memory_allocated() // (1024 * 1024))
print("SMOKE2 DONE")

