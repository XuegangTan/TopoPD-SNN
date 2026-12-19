# TopoPD-SNN


## Installation

Use Python 3.10 in a clean environment. From the project root, run

```bash
python -m pip install -r requirements.txt
```

## Minimal forward pass

The following example runs a forward pass with randomly initialized weights
and a synthetic RGB image scaled to `[-1, 1]`.

```python
import torch
from models.coarse_unet import StrongCoarseUNet
from models.event_head import TopologyEventHead
from models.spiking_refiner import SpikingTopologyRefiner

coarse = StrongCoarseUNet().eval().requires_grad_(False)
event_head = TopologyEventHead().eval()
refiner = SpikingTopologyRefiner(T=4, surrogate_mode="topo_mpd", topo_alpha=1.0).eval()

x = torch.rand(1, 3, 512, 512) * 2 - 1
with torch.inference_mode():
    z0, features = coarse(x)
    p0 = z0.sigmoid()
    uncertainty = 4 * p0 * (1 - p0)
    event_logits = event_head(features, p0, uncertainty)
    logits, stats = refiner(features, z0, event_logits, uncertainty)
    mask = logits.sigmoid() >= 0.5

print(mask.shape)  # torch.Size([1, 1, 512, 512])
```
