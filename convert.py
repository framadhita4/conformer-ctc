import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Optional

import torch
from safetensors.torch import save_file

_PRECISION_MAP = {
    "keep": None,
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a PyTorch checkpoint (.pt) to safetensors with optional precision casting."
    )
    parser.add_argument(
        "-i",
        "--input",
        default="best_wer.pt",
        help="Path to the input PyTorch checkpoint (default: best_wer.pt).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Path to the output .safetensors file (default: <input>.safetensors).",
    )
    parser.add_argument(
        "--precision",
        "--dtype",
        dest="precision",
        choices=list(_PRECISION_MAP.keys()),
        default="keep",
        help="Target floating-point precision for model weights (default: keep).",
    )
    return parser.parse_args()


def convert_checkpoint(
    pt_path: str,
    sf_path: Optional[str] = None,
    precision: str = "keep",
) -> str:
    target_dtype = _PRECISION_MAP[precision]
    out_path = sf_path or str(Path(pt_path).with_suffix(".safetensors"))

    # weights_only=False is needed for checkpoints in this repo that pickle TurboCTCConfig
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

    # Extract model weights (fallback to ckpt itself if it is already a raw state_dict)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    # safetensors requires contiguous tensors and does not allow non-tensor entries.
    # Only cast floating-point tensors so integer buffers (e.g. num_batches_tracked) stay intact.
    tensors = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach()
        if target_dtype is not None and t.is_floating_point():
            t = t.to(dtype=target_dtype)
        tensors[k] = t.contiguous()

    metadata = {}
    if isinstance(ckpt, dict) and "model_config" in ckpt:
        cfg = ckpt["model_config"]
        metadata["model_config"] = json.dumps(asdict(cfg) if is_dataclass(cfg) else cfg)
    if precision != "keep":
        metadata["precision"] = precision

    save_file(tensors, out_path, metadata=metadata or None)
    return out_path


def main() -> None:
    args = parse_args()
    out_path = convert_checkpoint(args.input, args.output, precision=args.precision)
    print(f"Saved {out_path} (precision={args.precision})")


if __name__ == "__main__":
    main()