"""Minimal import shim for TS-Lib models that import reformer_pytorch but do not use it.

PatchTST imports LSHSelfAttention at module import time; the current environment
does not have reformer-pytorch. The class is never instantiated by PatchTST.
"""
import torch.nn as nn


class LSHSelfAttention(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise RuntimeError("reformer_pytorch shim: LSHSelfAttention is not used by this harness")
