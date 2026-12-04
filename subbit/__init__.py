"""trit-tree / subbit: neural-network weights stored as PRNG seeds or ternary trees."""
from .codec import (SeedCode, encode, decode, alpha_grad, requantize, codebook,
                    quantize_alpha, dequantize_alpha, relative_error)
from . import tree, treenet

__all__ = ["SeedCode", "encode", "decode", "alpha_grad", "requantize", "codebook",
           "quantize_alpha", "dequantize_alpha", "relative_error", "tree", "treenet"]
__version__ = "0.2.0"
