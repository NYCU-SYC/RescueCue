"""Shared geometry for full-field, fixed in-plane preprocessing.

Shapes and spacings passed here must already be in plans' transposed order.
The first spatial axis is preserved; only the last two axes are resized.
"""
import numpy as np


FULL_FOV_POLICY = 'full_fov_fixed512_v1'


def fixed512_geometry(shape, spacing):
    shape = np.asarray(shape, dtype=np.int64)
    spacing = np.asarray(spacing, dtype=float)
    if shape.ndim != 1 or shape.size not in (2, 3) or spacing.shape != shape.shape:
        raise ValueError('Expected matching 2D or 3D shape and spacing')
    if np.any(shape <= 0) or np.any(spacing <= 0) or not np.all(np.isfinite(spacing)):
        raise ValueError('Shape and spacing must be positive and finite')
    new_shape = shape.copy()
    new_shape[-2:] = 512
    effective_spacing = spacing * shape / new_shape
    return new_shape, effective_spacing
