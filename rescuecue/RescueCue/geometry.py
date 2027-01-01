"""CRPD passive geometry replay, isolated from all older learning objectives.

Verified geometry-only helpers copied from PRSC; the exact source hashes are
recorded below. No PRSC Trainer, sampler, target, or loss is imported.
"""
from __future__ import annotations
import copy
import hashlib
import random
from contextlib import contextmanager
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Tuple
import numpy as np
import torch
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform, _compute_kernel_size
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert2DTo3DTransform, Convert3DTo2DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
_UINT32_MAX = 2**32 - 1


# Geometry source data_contract.py SHA256 6b759da91fbaaadc6466061d9843860c66961ceed7eaf9c931b2d5d5357b2c72

def _seed32(seed: int) -> int:
    return int(seed % _UINT32_MAX)

@contextmanager
def _isolated_rng(seed: int):
    """Seed legacy NumPy/Torch RNGs without perturbing the caller process."""

    np_state = np.random.get_state()
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    try:
        seed = _seed32(seed)
        np.random.seed(seed)
        random.seed(seed)
        # torch.manual_seed also seeds every CUDA device. Data augmentation is
        # CPU-only and must not perturb the Student/Teacher CUDA RNG streams.
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)

def _spatial_parameter_trace(params: Mapping[str, Any]) -> Mapping[str, Any]:
    affine = params.get("affine")
    offsets = params.get("elastic_offsets")
    trace: Dict[str, Any] = {
        "center_location_in_pixels": [float(i) for i in params["center_location_in_pixels"]],
        "affine": None if affine is None else np.asarray(affine).round(9).tolist(),
        "elastic_offsets": None,
    }
    if offsets is not None:
        raw = offsets.detach().cpu().contiguous().numpy().tobytes()
        trace["elastic_offsets"] = {
            "shape": list(offsets.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return trace

def _disable_timing_dependent_kernels(transform: Any) -> None:
    """Make mathematically equivalent DA kernels independent of host timing."""

    if type(transform).__name__ == "GaussianBlurTransform" and hasattr(transform, "benchmark"):
        transform.benchmark = False
    for child in getattr(transform, "transforms", ()):
        _disable_timing_dependent_kernels(child)
    child = getattr(transform, "transform", None)
    if child is not None:
        _disable_timing_dependent_kernels(child)

def _apply_common_transforms(
    image: np.ndarray,
    semantic: np.ndarray,
    instance_ids: Optional[np.ndarray],
    valid_mask: Optional[np.ndarray],
    transforms: Any,
) -> Tuple[torch.Tensor, Any, Optional[torch.Tensor], Optional[torch.Tensor], Mapping[str, Any]]:
    result = _apply_common_transforms_impl(
        image, semantic, instance_ids, valid_mask, transforms,
        cue_coverage=None, hard_ids=None,
    )
    return result[0], result[1], result[2], result[3], result[6]


def _compact_integer_map(value: Optional[np.ndarray]) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if value is None:
        return None, None
    tensor = torch.from_numpy(np.array(value, dtype=np.int64, copy=True))
    original = torch.unique(tensor, sorted=True)
    return torch.searchsorted(original, tensor).to(torch.int32), original


def _restore_integer_map(value: Optional[torch.Tensor], original: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if original is None:
        raise RuntimeError("Categorical side-map restoration metadata is missing")
    return original[value.to(torch.long)].to(torch.int64).contiguous()


def erode_augmentation_support(
    cue_coverage: torch.Tensor,
    radii: Sequence[int],
) -> torch.Tensor:
    """Exclude every voxel whose selected filter footprint leaves support."""

    import torch.nn.functional as F

    coverage = cue_coverage.to(torch.bool)
    if coverage.ndim != 4:
        raise ValueError("cue_coverage must have shape C,D,H,W")
    radius = tuple(map(int, radii))
    if len(radius) != 3 or any(value < 0 for value in radius):
        raise ValueError("augmentation support radii must be three nonnegative integers")
    if not any(radius):
        return coverage.contiguous()
    invalid = (~coverage).float().unsqueeze(1)
    rz, ry, rx = radius
    invalid = F.pad(invalid, (rx, rx, ry, ry, rz, rz), mode="constant", value=1.0)
    invalid = F.max_pool3d(
        invalid, kernel_size=(2 * rz + 1, 2 * ry + 1, 2 * rx + 1), stride=1)
    return (~invalid.bool()).squeeze(1).contiguous()


def _blur_coverage(
    coverage: torch.Tensor,
    params: Mapping[str, Any],
) -> torch.Tensor:
    applied = [int(i) for i in torch.where(params["apply_to_channel"])[0].tolist()]
    radii = [0, 0, 0]
    for position, channel in enumerate(applied):
        if channel >= 2:  # privileged T1c never controls Student cue support
            continue
        for axis, sigma in enumerate(params["sigmas"][position]):
            kernel = int(_compute_kernel_size(float(sigma), truncate=6))
            radii[axis] = max(radii[axis], (kernel - 1) // 2)
    return erode_augmentation_support(coverage, radii) if any(radii) else coverage


def _low_resolution_coverage(
    coverage: torch.Tensor,
    params: Mapping[str, Any],
) -> torch.Tensor:
    import torch.nn.functional as F

    result = coverage.to(torch.bool)
    original_shape = tuple(map(int, result.shape[1:]))
    for channel, scales in zip(params["apply_to_channel"], params["scales"]):
        if int(channel) >= 2:
            continue
        new_shape = [round(size * float(scale)) for size, scale in zip(original_shape, scales)]
        mapped = F.interpolate(result.float()[None], new_shape, mode="nearest-exact")
        mapped = F.interpolate(mapped, original_shape, mode={1: "linear", 2: "bilinear", 3: "trilinear"}[len(original_shape)])[0]
        result = result & (mapped >= (1.0 - 1e-6))
    return result.contiguous()


def _apply_captured_transform(
    transform: Any,
    data: MutableMapping[str, Any],
    coverage: Optional[torch.Tensor],
) -> tuple[MutableMapping[str, Any], Optional[torch.Tensor]]:
    """Apply one transform with one parameter draw and replay its T1/T2 footprint."""

    if isinstance(transform, RandomTransform):
        wrapper_params = transform.get_parameters(**data)
        if not wrapper_params["apply_transform"]:
            return data, coverage
        return _apply_captured_transform(transform.transform, data, coverage)
    params = transform.get_parameters(**data)
    data = transform.apply(data, **params)
    if coverage is not None and isinstance(transform, GaussianBlurTransform):
        coverage = _blur_coverage(coverage, params)
    elif coverage is not None and isinstance(transform, SimulateLowResolutionTransform):
        coverage = _low_resolution_coverage(coverage, params)
    return data, coverage


def _apply_common_transforms_with_sidecars(
    image: np.ndarray,
    semantic: np.ndarray,
    instance_ids: np.ndarray,
    valid_mask: np.ndarray,
    cue_coverage: np.ndarray,
    hard_ids: np.ndarray,
    transforms: Any,
) -> tuple[torch.Tensor, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Mapping[str, Any]]:
    """Replay geometry once for labels and RC sidecars without exposing them to intensity DA."""

    result = _apply_common_transforms_impl(
        image, semantic, instance_ids, valid_mask, transforms,
        cue_coverage=cue_coverage, hard_ids=hard_ids,
    )
    if any(value is None for value in result[2:6]):
        raise RuntimeError("RC sidecar replay unexpectedly returned a missing tensor")
    return result  # type: ignore[return-value]


def _apply_common_transforms_impl(
    image: np.ndarray,
    semantic: np.ndarray,
    instance_ids: Optional[np.ndarray],
    valid_mask: Optional[np.ndarray],
    transforms: Any,
    *,
    cue_coverage: Optional[np.ndarray],
    hard_ids: Optional[np.ndarray],
) -> tuple[torch.Tensor, Any, Optional[torch.Tensor], Optional[torch.Tensor],
           Optional[torch.Tensor], Optional[torch.Tensor], Mapping[str, Any]]:
    data: MutableMapping[str, Any] = {
        "image": torch.from_numpy(np.array(image, copy=True)).float(),
        "segmentation": torch.from_numpy(np.array(semantic, copy=True)).to(torch.int16),
    }
    # The stock GaussianBlur benchmark selects FFT vs convolution from wall-clock
    # timing. Both implement the same augmentation, but the choice can differ by
    # worker and alter low bits. Fixed kernels are required for exact replay.
    _disable_timing_dependent_kernels(transforms)
    # Sparse native sidecars use uint32. Torch 2.2 cannot ingest that NumPy
    # dtype; widen losslessly before crossing the NumPy/Torch boundary.
    ids, original_ids = _compact_integer_map(instance_ids)
    hard, original_hard_ids = _compact_integer_map(hard_ids)
    valid = None if valid_mask is None else torch.from_numpy(np.array(valid_mask, copy=True)).to(torch.uint8)
    coverage = (None if cue_coverage is None else
                torch.from_numpy(np.array(cue_coverage, copy=True)).to(torch.float32))
    has_rc = coverage is not None
    if ids is not None and (valid is None or (hard is None) == has_rc):
        raise ValueError("RC sidecars must be either all supplied or all omitted")
    sequence = transforms.transforms if isinstance(transforms, ComposeTransforms) else [transforms]
    trace: Dict[str, Any] = {"spatial": [], "mirror_axes": []}
    pseudo_side_channels: Optional[Tuple[int, ...]] = None

    for transform in sequence:
        if isinstance(transform, Convert3DTo2DTransform):
            data = transform(**data)
            if ids is not None:
                side_maps = (ids, valid, coverage, hard) if has_rc else (ids, valid)
                pseudo_side_channels = tuple(int(v.shape[0]) for v in side_maps)
                ids = transform._apply_to_segmentation(ids)
                valid = transform._apply_to_segmentation(valid)
                if has_rc:
                    coverage = transform._apply_to_segmentation(coverage)
                    hard = transform._apply_to_segmentation(hard)
            continue
        if isinstance(transform, Convert2DTo3DTransform):
            data = transform(**data)
            if ids is not None:
                if pseudo_side_channels is None:
                    raise RuntimeError("Convert2DTo3DTransform encountered without side-map 3D-to-2D state")
                restored = []
                side_maps = (ids, valid, coverage, hard) if has_rc else (ids, valid)
                for value, channels in zip(side_maps, pseudo_side_channels):
                    restored.append(value.reshape((channels, value.shape[0] // channels, *value.shape[1:])))
                ids, valid = restored[:2]
                if has_rc:
                    coverage, hard = restored[2:]
                pseudo_side_channels = None
            continue
        if isinstance(transform, SpatialTransform):
            params = transform.get_parameters(**data)  # exactly one geometry draw
            data = transform.apply(data, **params)
            if ids is not None:
                nearest = copy.copy(transform)
                nearest.mode_seg = "nearest"
                ids = nearest._apply_to_segmentation(ids, **params)
                valid = nearest._apply_to_segmentation(valid, **params)
                if has_rc:
                    hard = nearest._apply_to_segmentation(hard, **params)
                    # Coverage follows the image interpolation path with zero
                    # padding, then is thresholded strictly below. This marks only
                    # output pixels whose complete bilinear stencil came from the
                    # prepared T1/T2 field of view.
                    coverage = transform._apply_to_image(coverage, **params)
            trace["spatial"].append(_spatial_parameter_trace(params))
            continue
        if isinstance(transform, MirrorTransform):
            params = transform.get_parameters(**data)  # exactly one mirror draw
            data = transform.apply(data, **params)
            if ids is not None:
                ids = transform._apply_to_segmentation(ids, **params)
                valid = transform._apply_to_segmentation(valid, **params)
                if has_rc:
                    coverage = transform._apply_to_segmentation(coverage, **params)
                    hard = transform._apply_to_segmentation(hard, **params)
            trace["mirror_axes"].append([int(i) for i in params["axes"]])
            continue

        # Intensity transforms see all paired image channels. Side maps never enter
        # this dictionary. The two filter transforms replay only their sampled
        # T1/T2 footprint into coverage, using the same captured parameters.
        data, coverage = _apply_captured_transform(transform, data, coverage)

    if pseudo_side_channels is not None:
        raise RuntimeError("Unbalanced dummy-2D transform sequence")
    if ids is not None:
        ids = _restore_integer_map(ids, original_ids)
        valid = valid.to(torch.bool).contiguous()
        if has_rc:
            hard = _restore_integer_map(hard, original_hard_ids)
            coverage = (coverage >= (1.0 - 1e-6)).to(torch.bool).contiguous()
    return data["image"].contiguous(), data["segmentation"], ids, valid, coverage, hard, trace

# Geometry source prepare_instance_metadata.py SHA256 a5d8c47efc50c9eb39428577808afea0be19e5d9d926f21f772979736ddc4411

def resample_side_maps_nearest(
    instance_ids: np.ndarray,
    valid_mask: np.ndarray,
    new_shape: Sequence[int],
    original_spacing: Sequence[float],
    target_spacing: Sequence[float],
    *,
    force_separate_z: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample both passive side maps with categorical nearest-neighbor rules."""
    from .preprocessing.resampling import resample_data_or_seg_to_shape

    ids = np.asarray(instance_ids)
    valid = np.asarray(valid_mask, dtype=bool)
    if ids.shape != valid.shape or ids.ndim != 3:
        raise ValueError("instance_ids and valid_mask must have the same 3D shape")
    kwargs = {
        "is_seg": True,
        "order": 0,
        "order_z": 0,
        "force_separate_z": force_separate_z,
    }
    mapped_ids = resample_data_or_seg_to_shape(
        ids[None], new_shape, original_spacing, target_spacing, **kwargs,
    )[0].astype(np.uint32, copy=False)
    mapped_valid = resample_data_or_seg_to_shape(
        valid[None].astype(np.uint8), new_shape, original_spacing, target_spacing, **kwargs,
    )[0].astype(bool, copy=False)
    return mapped_ids, mapped_valid


def preprocessing_cue_coverage(
    old_shape: Sequence[int],
    new_shape: Sequence[int],
    original_spacing: Sequence[float],
    target_spacing: Sequence[float],
    *,
    order: int = 3,
    order_z: int = 0,
    force_separate_z: bool | None = None,
) -> np.ndarray:
    """Conservative support for the actual nnU-Net image resampling stencil.

    nnU-Net uses edge padding for image resampling. RC cues may not treat edge
    extrapolation as observed anatomy, so this mask excludes output centers
    whose interpolation stencil reaches beyond the cropped T1/T2 source.
    """

    from .preprocessing.resampling import determine_do_sep_z_and_axis

    old = np.asarray(old_shape, dtype=np.int64)
    new = np.asarray(new_shape, dtype=np.int64)
    if old.shape != (3,) or new.shape != (3,) or np.any(old <= 0) or np.any(new <= 0):
        raise ValueError("Cue coverage shapes must be positive 3D shapes")
    if np.array_equal(old, new):
        return np.ones(tuple(map(int, new)), dtype=bool)
    separate, axis = determine_do_sep_z_and_axis(
        force_separate_z, list(map(float, original_spacing)), list(map(float, target_spacing)))
    lowres_axis = None if not separate else int(np.asarray(axis).reshape(-1)[0])
    support = []
    for dim, (source_size, target_size) in enumerate(zip(old, new)):
        interpolation_order = int(order_z if dim == lowres_axis else order)
        coords = (np.arange(int(target_size), dtype=np.float64) + 0.5) * (
            float(source_size) / float(target_size)) - 0.5
        if interpolation_order == 0:
            valid = (coords >= 0.0) & (coords <= float(source_size - 1))
        else:
            # Cubic order 3 has a four-sample local reconstruction stencil.
            # Requiring floor(x)-1..floor(x)+2 to be in bounds excludes every
            # location that would otherwise consume nnU-Net's edge extension.
            radius_left = interpolation_order // 2
            radius_right = interpolation_order - radius_left
            floors = np.floor(coords).astype(np.int64)
            valid = ((floors - radius_left) >= 0) & ((floors + radius_right) < source_size)
        support.append(valid)
    return (support[0][:, None, None] & support[1][None, :, None] &
            support[2][None, None, :]).astype(bool, copy=False)
