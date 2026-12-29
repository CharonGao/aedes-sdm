import inspect
import tabpfn
print("tabpfn version:", getattr(tabpfn, "__version__", "?"))
from tabpfn import TabPFNClassifier
print("TabPFNClassifier init:", list(inspect.signature(TabPFNClassifier.__init__).parameters))
print("TabPFNClassifier fit:", inspect.signature(TabPFNClassifier.fit))
try:
    from tabpfn.finetuning.finetuned_classifier import FinetunedTabPFNClassifier
    print("FinetunedTabPFNClassifier init:", list(inspect.signature(FinetunedTabPFNClassifier.__init__).parameters))
    print("FinetunedTabPFNClassifier fit:", inspect.signature(FinetunedTabPFNClassifier.fit))
except Exception as e:
    print("FinetunedTabPFNClassifier import failed:", repr(e))
try:
    from tabpfn.constants import ModelVersion
    print("ModelVersion values:", [m.value for m in ModelVersion])
except Exception as e:
    print("ModelVersion failed:", repr(e))
import tabicl
print("tabicl version:", getattr(tabicl, "__version__", "?"))
print("tabicl classifier-ish exports:", [n for n in dir(tabicl) if "Classifier" in n])
for cname in ["TabICLClassifier", "FinetunedTabICLClassifier"]:
    c = getattr(tabicl, cname, None)
    if c is not None:
        print(cname, "init:", list(inspect.signature(c.__init__).parameters))
        print(cname, "fit:", inspect.signature(c.fit))
print("INSPECT DONE")

