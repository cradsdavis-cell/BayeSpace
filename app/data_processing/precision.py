"""
Numerical precision. JAX computes in 32-bit floats unless told otherwise, which is too coarse for
models whose terms span many orders of magnitude (a plume concentration, a likelihood far from its
peak). BayeSpace therefore switches JAX to 64-bit when it is imported.

Set the environment variable ``BAYESPACE_X64=0`` before importing to keep JAX's 32-bit default, for
example on a GPU where 64-bit is slow.
"""
import os
import warnings

import jax


def enable_double_precision() -> bool:
    """Switch JAX to 64-bit unless ``BAYESPACE_X64=0`` is set. Returns whether 64-bit is on."""
    if os.environ.get('BAYESPACE_X64', '1').strip().lower() not in ('0', 'false', 'no', 'off'):
        jax.config.update('jax_enable_x64', True)
    return bool(jax.config.jax_enable_x64)


def warn_if_single_precision(who: str) -> None:
    """Warn that results are being computed in 32-bit."""
    if not jax.config.jax_enable_x64:
        warnings.warn(
            f"{who} - JAX is running in 32-bit. Sums over many data points and models spanning many orders "
            f"of magnitude lose accuracy at this precision. Unset BAYESPACE_X64, or call "
            f"jax.config.update('jax_enable_x64', True) before building the model, unless you chose 32-bit on purpose.",
            RuntimeWarning, stacklevel=3)
