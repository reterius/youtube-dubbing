#!/usr/bin/env python3
import sys
print("exe", sys.executable)
try:
    import torch
    print("torch", torch.__version__)
except Exception as e:
    print("torch_fail", e)
