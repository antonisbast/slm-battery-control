"""GPU-layer check: imports, 4-bit bitsandbytes, Triton JIT, torchcodec."""
import importlib
import os

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")

import torch

print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|",
      torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0),
      "| bf16 supported", torch.cuda.is_bf16_supported())

import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastModel  # noqa: F401

for name in ("unsloth", "unsloth_zoo", "transformers", "tokenizers", "peft", "trl",
             "accelerate", "bitsandbytes", "triton", "torchao", "torchcodec",
             "datasets", "huggingface_hub", "cut_cross_entropy"):
    try:
        mod = importlib.import_module(name)
        print(f"  {name:18s} {getattr(mod, '__version__', '?')}")
    except Exception as exc:  # report every failure, keep going
        print(f"  {name:18s} IMPORT FAILED: {type(exc).__name__}: {str(exc)[:160]}")

import bitsandbytes as bnb

lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.float16, quant_type="nf4").cuda()
x = torch.randn(8, 1024, device="cuda", dtype=torch.float16)
y = lin(x)
torch.cuda.synchronize()
print("bnb nf4 Linear4bit forward OK", tuple(y.shape), y.dtype)

import triton
import triton.language as tl


@triton.jit
def _add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m) + tl.load(y_ptr + offs, mask=m), mask=m)


a = torch.randn(4096, device="cuda")
b = torch.randn(4096, device="cuda")
o = torch.empty_like(a)
_add[(4,)](a, b, o, 4096, BLOCK=1024)
torch.cuda.synchronize()
print("triton JIT kernel OK (Python.h + sm_121):", bool(torch.allclose(o, a + b)))
