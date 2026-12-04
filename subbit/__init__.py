"""subbit: neural-network weights stored as PRNG seeds, well under 1 bit per weight."""
from .codec import (SeedCode, encode, decode, alpha_grad, requantize, codebook,
                    quantize_alpha, dequantize_alpha, relative_error)

__all__ = ["SeedCode", "encode", "decode", "alpha_grad", "requantize", "codebook",
           "quantize_alpha", "dequantize_alpha", "relative_error"]
__version__ = "0.1.0"
