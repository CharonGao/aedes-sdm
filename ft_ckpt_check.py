import os
import numpy as np
from tabpfn import TabPFNClassifier

X = np.random.RandomState(0).randn(300, 8)
y = (X[:, 0] + X[:, 1] > 0).astype(int)
clf = TabPFNClassifier(model_path=os.path.expanduser("~/aedes-sdm/finetunes/ft_2sp.ckpt"),
                       device="cuda", n_estimators=2)
clf.fit(X, y)
print("finetuned ckpt loads & predicts:", clf.predict(X[:4]))
print("FT CKPT OK")

