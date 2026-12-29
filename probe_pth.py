import os
import torch

p = os.path.expanduser("~/aedes-sdm/finetunes/ft_all/checkpoint_93K_5.pth")
c = torch.load(p, map_location="cpu", weights_only=False)
print("type:", type(c))
if isinstance(c, dict):
    for k, v in c.items():
        if isinstance(v, dict):
            print(k, "dict keys:", list(v.keys())[:15])
        elif isinstance(v, torch.Tensor):
            print(k, "tensor", tuple(v.shape))
        else:
            print(k, type(v).__name__, repr(v)[:100])

