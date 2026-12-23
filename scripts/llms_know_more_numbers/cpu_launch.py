"""Run an upstream script with CUDA and MPS hidden, so device_map="auto" places the model on CPU.

The upstream file is executed unchanged via runpy; only torch's device probes are patched.
Usage: python cpu_launch.py <upstream_script.py> [args...]
"""
import runpy
import sys

import torch

torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
