"""Detached, FP32 in-plane rescue cues for CRPD-RC.

The input is the augmented Student tensor in ``[B,2,D,H,W]`` order (T1, T2).
Each modality contributes four cues ordered as ``c1..c4``.  Every cue is
exactly zero unless the complete 35 x 35 source-geometry coverage window is
valid.  No cue or coverage signal is used by formal Student inference.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch
from torch.nn import functional as F

from .contract import require


CUE_NAMES = tuple(f"{modality}_{cue}" for modality in ("t1", "t2")
                  for cue in ("c1_near", "c2_far", "c3_logvariance", "c4_energy"))
_EPS = 1e-6


def _separable_sum_optimized(planes: torch.Tensor, width: int) -> torch.Tensor:
    """Batched separable box sum; peak intermediates have input/output size."""
    horizontal = planes.new_ones((1, 1, 1, width))
    vertical = planes.new_ones((1, 1, width, 1))
    value = F.conv2d(planes, horizontal, padding=(0, width // 2))
    return F.conv2d(value, vertical, padding=(width // 2, 0))


def _separable_sum_reference(planes: torch.Tensor, width: int) -> torch.Tensor:
    """Independent bounded path that evaluates each 2D plane separately."""
    horizontal = planes.new_ones((1, 1, 1, width))
    vertical = planes.new_ones((1, 1, width, 1))
    result = []
    for plane in planes.unbind(0):
        value = F.conv2d(plane[None], horizontal, padding=(0, width // 2))
        result.append(F.conv2d(value, vertical, padding=(width // 2, 0)))
    return torch.cat(result, dim=0) if result else planes.clone()


def _four_neighbor_energy(planes: torch.Tensor) -> torch.Tensor:
    padded = F.pad(planes, (1, 1, 1, 1))
    height, width = planes.shape[-2:]
    left = padded[..., 1:1 + height, 0:width]
    right = padded[..., 1:1 + height, 2:2 + width]
    up = padded[..., 0:height, 1:1 + width]
    down = padded[..., 2:2 + height, 1:1 + width]
    return ((planes - left).square() + (planes - right).square()
            + (planes - up).square() + (planes - down).square()) * 0.25


@contextlib.contextmanager
def _strict_fp32_convolution():
    """Disable convolution TF32 locally and restore the process flag."""
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


def _window_moments_optimized(planes: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 separable Welford/Chan mean and M2 for a square window."""
    radius = width // 2
    horizontal = F.pad(planes, (radius, radius, 0, 0))
    mean = torch.zeros_like(planes)
    m2 = torch.zeros_like(planes)
    count = 0.0
    for offset in range(width):
        value = horizontal[..., offset:offset + planes.shape[-1]]
        count += 1.0
        delta = value - mean
        mean = mean + delta / count
        m2 = m2 + delta * (value - mean)

    vertical_mean = F.pad(mean, (0, 0, radius, radius))
    vertical_m2 = F.pad(m2, (0, 0, radius, radius))
    result_mean = torch.zeros_like(planes)
    result_m2 = torch.zeros_like(planes)
    count = 0.0
    for offset in range(width):
        group_mean = vertical_mean[..., offset:offset + planes.shape[-2], :]
        group_m2 = vertical_m2[..., offset:offset + planes.shape[-2], :]
        if count == 0:
            result_mean, result_m2 = group_mean.clone(), group_m2.clone()
            count = float(width)
            continue
        new_count = count + width
        delta = group_mean - result_mean
        result_m2 = result_m2 + group_m2 + delta.square() * (count * width / new_count)
        result_mean = result_mean + delta * (width / new_count)
        count = new_count
    return result_mean, result_m2.clamp_min(0.0)


def _window_moments_reference(planes: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Plane-wise reference implementation of the same stable moments."""
    means, m2s = [], []
    for plane in planes.unbind(0):
        mean, m2 = _window_moments_optimized(plane[None], width)
        means.append(mean); m2s.append(m2)
    return (torch.cat(means, 0), torch.cat(m2s, 0)) if means else (planes.clone(), planes.clone())


def _subtract_region_moments(
    total_mean: torch.Tensor, total_m2: torch.Tensor, total_count: int,
    sub_mean: torch.Tensor, sub_m2: torch.Tensor, sub_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse Chan merge: moments of ``total minus sub`` without raw moments."""
    remainder_count = total_count - sub_count
    require(remainder_count > 0, "moment subtraction requires a nonempty remainder")
    remainder_mean = total_mean + (total_mean - sub_mean) * (sub_count / remainder_count)
    delta = remainder_mean - sub_mean
    cross = delta.square() * (sub_count * remainder_count / total_count)
    remainder_m2 = (total_m2 - sub_m2 - cross).clamp_min(0.0)
    return remainder_mean, remainder_m2


def _optional_maps(
    shape: torch.Size,
    device: torch.device,
    ids: torch.Tensor | None,
    rescue_ids: torch.Tensor | None,
    hard_ids: torch.Tensor | None,
    y: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    checked = []
    for tensor, name, boolean in ((ids, "ids", False), (rescue_ids, "rescue_ids", True),
                                  (hard_ids, "hard_ids", False)):
        if tensor is None:
            checked.append(None)
            continue
        require(isinstance(tensor, torch.Tensor) and tensor.ndim == 4 and tensor.shape == shape,
                f"{name} must have shape [B,D,H,W]")
        if boolean:
            require(tensor.dtype == torch.bool,
                    "rescue_ids is a Boolean voxel map, not a list of IDs")
            checked.append(tensor.to(device=device))
        else:
            require(not tensor.is_floating_point() or bool(torch.equal(tensor, tensor.round())),
                    f"{name} must contain categorical integers")
            value = tensor.to(device=device, dtype=torch.long)
            require(bool(torch.all(value >= 0)), f"{name} must be nonnegative")
            checked.append(value)
    target = None
    if y is not None:
        require(isinstance(y, torch.Tensor) and y.ndim == 4 and y.shape == shape
                and (not y.is_floating_point() or bool(torch.equal(y, y.round())))
                and bool(torch.all((y == 0) | (y == 1))),
                "y must be binary [B,D,H,W]")
        target = y.to(device=device, dtype=torch.long)
    return (*checked, target)


def _coverage_stats(
    supplied: torch.Tensor,
    covered: torch.Tensor,
    ids: torch.Tensor | None,
    rescue: torch.Tensor | None,
    hard: torch.Tensor | None,
    y: torch.Tensor | None,
) -> dict:
    def counts(mask: torch.Tensor) -> dict:
        eligible = int(mask.sum().item())
        retained = int((mask & covered).sum().item())
        return {"eligible_voxels": eligible, "covered_voxels": retained,
                "covered_fraction": float(retained / eligible) if eligible else 0.0}

    result = {"overall": counts(torch.ones_like(covered)),
              "supplied_valid": counts(supplied)}
    if ids is not None:
        result["ids"] = counts(ids > 0)
        per_id = {}
        for batch in range(ids.shape[0]):
            for component in torch.unique(ids[batch][ids[batch] > 0], sorted=True):
                per_id[f"{batch}:{int(component.item())}"] = counts(
                    (ids == component) &
                    (torch.arange(ids.shape[0], device=ids.device)[:, None, None, None] == batch))
        result["per_id"] = per_id
    if rescue is not None:
        result["rescue"] = counts(rescue)
    if hard is not None:
        result["hard"] = counts(hard > 0)
    if y is not None:
        result["foreground"] = counts(y == 1)
        result["background"] = counts(y == 0)
    return result


def _saturation_stats(
    pre: torch.Tensor,
    post: torch.Tensor,
    covered: torch.Tensor,
    ids: torch.Tensor | None,
    rescue: torch.Tensor | None,
    hard: torch.Tensor | None,
    y: torch.Tensor | None,
) -> dict:
    strata = {"overall": covered}
    if ids is not None:
        strata["ids"] = covered & (ids > 0)
    if rescue is not None:
        strata["rescue"] = covered & rescue
    if hard is not None:
        strata["hard"] = covered & (hard > 0)
    if y is not None:
        strata["foreground"] = covered & (y == 1)
        strata["background"] = covered & (y == 0)
    result = {}
    for cue_index, name in enumerate(CUE_NAMES):
        cue_stats = {}
        for stratum, mask in strata.items():
            denominator = int(mask.sum().item())
            before = int(((pre[:, cue_index].abs() > 3.0) & mask).sum().item())
            after = int(((post[:, cue_index].abs() > 0.995) & mask).sum().item())
            cue_stats[stratum] = {
                "voxels": denominator,
                "pre_abs_gt_3": before,
                "post_abs_gt_0_995": after,
                "pre_fraction": float(before / denominator) if denominator else 0.0,
                "post_fraction": float(after / denominator) if denominator else 0.0,
            }
        cue_stats["pre_min"] = float(pre[:, cue_index][covered].min().item()) if bool(covered.any()) else 0.0
        cue_stats["pre_max"] = float(pre[:, cue_index][covered].max().item()) if bool(covered.any()) else 0.0
        result[name] = cue_stats
    return result


def compute_cues(
    data: torch.Tensor,
    coverage: torch.Tensor,
    *,
    ids: torch.Tensor | None = None,
    rescue_ids: torch.Tensor | None = None,
    hard_ids: torch.Tensor | None = None,
    y: torch.Tensor | None = None,
    backend: str = "optimized",
) -> tuple[torch.Tensor, dict]:
    """Compute the eight fixed local cues and numerical telemetry.

    ``coverage`` is a source-geometry Boolean map supplied by the data layer.
    ``rescue_ids`` is also Boolean; its name denotes rescue membership rather
    than a categorical identifier.  Optional maps affect telemetry only.
    """
    require(isinstance(data, torch.Tensor) and data.ndim == 5 and data.shape[1] == 2,
            "cue data must have shape [B,2,D,H,W]")
    require(isinstance(coverage, torch.Tensor) and coverage.ndim == 4
            and coverage.shape == (data.shape[0], *data.shape[2:])
            and coverage.dtype == torch.bool,
            "coverage must be Boolean [B,D,H,W]")
    require(backend in ("reference", "optimized"), "unknown cue backend")
    require(data.shape[-2] > 0 and data.shape[-1] > 0, "cue planes must be nonempty")
    sum_box: Callable[[torch.Tensor, int], torch.Tensor] = (
        _separable_sum_reference if backend == "reference" else _separable_sum_optimized)
    moments = (_window_moments_reference if backend == "reference"
               else _window_moments_optimized)

    with torch.no_grad(), torch.autocast(device_type=data.device.type, enabled=False), _strict_fp32_convolution():
        value = data.detach().float()
        require(bool(torch.isfinite(value).all()), "cue input must be finite")
        supplied = coverage.detach().to(device=value.device)
        ids, rescue, hard, target = _optional_maps(
            supplied.shape, value.device, ids, rescue_ids, hard_ids, y)
        batch, channels, depth, height, width = value.shape
        planes = value.reshape(batch * channels * depth, 1, height, width)
        mean_a, m2_a = moments(planes, 9)
        mean_21, m2_21 = moments(planes, 21)
        mean_35, m2_35 = moments(planes, 35)
        mean_b, m2_b = _subtract_region_moments(mean_21, m2_21, 441, mean_a, m2_a, 81)
        mean_c, m2_c = _subtract_region_moments(mean_35, m2_35, 1225, mean_21, m2_21, 441)
        var_a, var_b, var_c = m2_a / 81.0, m2_b / 360.0, m2_c / 784.0
        energy9, _ = moments(_four_neighbor_energy(planes), 9)
        pre_planes = torch.cat((
            (mean_a - mean_b) / (var_b + _EPS).sqrt(),
            (mean_a - mean_c) / (var_c + _EPS).sqrt(),
            0.5 * ((var_a + _EPS) / (var_b + _EPS)).log(),
            energy9 / (2.0 * var_b + _EPS),
        ), dim=1)
        require(bool(torch.isfinite(pre_planes).all()), "nonfinite pre-tanh cue")

        # [B,C,D,4,H,W] -> [B,C*4,D,H,W], ordered T1 c1..c4, T2 c1..c4.
        pre = pre_planes.reshape(batch, channels, depth, 4, height, width)
        pre = pre.permute(0, 1, 3, 2, 4, 5).reshape(batch, 8, depth, height, width)
        coverage_planes = supplied.reshape(batch * depth, 1, height, width).float()
        covered = (sum_box(coverage_planes, 35) == 1225.0).reshape(batch, depth, height, width)
        post = torch.tanh(pre)
        stats = {
            "backend": backend,
            "cue_names": list(CUE_NAMES),
            "coverage": _coverage_stats(supplied, covered, ids, rescue, hard, target),
            "saturation": _saturation_stats(pre, post, covered, ids, rescue, hard, target),
        }
        # Mask in place after telemetry so full-size execution does not retain
        # a third dense eight-channel temporary.
        post.mul_(covered[:, None])
        cues = post.detach().contiguous()
        require(cues.dtype == torch.float32 and bool(torch.isfinite(cues).all()),
                "cues must be finite FP32")
        require(bool(torch.all(cues.masked_select(~covered[:, None].expand_as(cues)) == 0)),
                "cues outside full 35 x 35 coverage must be exact zero")
    return cues, stats


__all__ = ["CUE_NAMES", "compute_cues"]
