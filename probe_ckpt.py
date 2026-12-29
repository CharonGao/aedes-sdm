import os
import torch

c = torch.load(os.path.expanduser("~/aedes-sdm/weights/v3/tabpfn-v3-classifier-v3_default.ckpt"),
               map_location="cpu", weights_only=False)
print("type:", type(c))
if isinstance(c, dict):
    for k, v in c.items():
        if isinstance(v, dict):
            print(k, "dict with keys:", list(v.keys())[:12])
        elif isinstance(v, torch.Tensor):
            print(k, "tensor", tuple(v.shape))
        else:
            print(k, type(v).__name__, repr(v)[:120])
else:
    print("top-level is not dict")

