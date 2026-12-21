import csv
import sys
import torch
from talkie import Talkie

print(sys.executable, torch.__version__, torch.version.cuda)
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 unavailable")
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, gpu.total_memory / 2**30, "GiB")
if "A100" not in gpu.name or gpu.total_memory < 28 * 2**30:
    raise SystemExit("Expected an A100 with at least 28 GiB")
x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
if not (x @ x).isfinite().all().item():
    raise SystemExit("CUDA matmul failed")
with open("data/questions.csv") as f:
    ids = [row["id"] for row in csv.DictReader(f)]
if len(ids) != 80640 or len(set(ids)) != len(ids):
    raise SystemExit("Invalid questions.csv")
print("A100/CUDA PREFLIGHT PASSED")
