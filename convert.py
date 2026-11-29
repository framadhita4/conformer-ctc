import json
from dataclasses import asdict, is_dataclass
import torch
from safetensors.torch import save_file

pt_path = "best_wer.pt"
sf_path = "best_wer.safetensors"

# weights_only=False is needed for checkpoints in this repo that pickle TurboCTCConfig
ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

# Extract model weights (fallback to ckpt itself if it is already a raw state_dict)
state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

# safetensors requires contiguous tensors and does not allow non-tensor entries
tensors = {k: v.detach().contiguous() for k, v in state_dict.items() if isinstance(v, torch.Tensor)}

metadata = {}
if isinstance(ckpt, dict) and "model_config" in ckpt:
    cfg = ckpt["model_config"]
    metadata["model_config"] = json.dumps(asdict(cfg) if is_dataclass(cfg) else cfg)

save_file(tensors, sf_path, metadata=metadata or None)