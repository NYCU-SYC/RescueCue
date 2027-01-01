"""Numerically explicit CRPD targets and losses.

The semantic target is authoritative. Native instance IDs only define the
component-balanced auxiliary measure; semantic foreground without a surviving
ID remains supervised by :func:`segmentation_loss` and is reported here.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .contract import RECIPE, require


class ResidualProjector(nn.Module):
    """The 65-feature projector with an optional zero-initialized cue branch."""

    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Linear(65, 32)
        self.activation = nn.SiLU()
        self.output = nn.Linear(32, 1)
        # nn.Linear has already initialized W1 with the recorded framework's
        # Kaiming-uniform rule. Lock the remaining protocol values without a
        # second W1 draw that would alter the seeded initialization stream.
        nn.init.zeros_(self.input.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        # Create this after both legacy Linear layers. torch.zeros consumes no
        # random numbers, so seeded construction of the legacy path is exact.
        self.W_c = nn.Parameter(torch.zeros(32, 8))

    def forward(self, features: torch.Tensor, cues: torch.Tensor | None = None) -> torch.Tensor:
        require(features.ndim >= 2 and features.shape[-1] == 65,
                "ResidualProjector expects [...,65] features")
        hidden = self.input(features)
        if cues is not None:
            require(isinstance(cues, torch.Tensor) and cues.shape == (*features.shape[:-1], 8),
                    "ResidualProjector cues must have shape [...,8]")
            hidden = hidden + F.linear(cues.float(), self.W_c)
        return torch.tanh(self.output(self.activation(hidden)))


def _spatial(tensor: torch.Tensor, name: str) -> torch.Tensor:
    require(isinstance(tensor, torch.Tensor) and tensor.ndim == 4,
            f"{name} must have shape [B,D,H,W]")
    return tensor


def _geometry(y: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor):
    y = _spatial(y, "y")
    ids = _spatial(ids, "ids")
    valid = _spatial(valid, "valid")
    require(y.shape == ids.shape == valid.shape, "y, ids and valid shapes differ")
    require(not y.is_floating_point() or bool(torch.equal(y, y.round())),
            "y must be binary categorical values")
    require(bool(torch.all((y == 0) | (y == 1))), "y must contain only 0 and 1")
    require(not ids.is_floating_point() or bool(torch.equal(ids, ids.round())),
            "ids must contain categorical integers")
    return y.to(torch.long), ids.to(torch.long), valid.to(torch.bool)


def fg_prob(logits: torch.Tensor) -> torch.Tensor:
    """Return foreground probability from two-class logits in FP32."""
    require(isinstance(logits, torch.Tensor) and logits.ndim == 5 and logits.shape[1] == 2,
            "logits must have shape [B,2,D,H,W]")
    return logits.float().softmax(dim=1)[:, 1]


def useful_residual(
    pf: torch.Tensor, ph: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detached GT-useful Full-minus-Shared residual and its Boolean mask."""
    pf = _spatial(pf, "pf").float()
    ph = _spatial(ph, "ph").float()
    y = _spatial(y, "y")
    require(pf.shape == ph.shape == y.shape, "pf, ph and y shapes differ")
    require(bool(torch.all((y == 0) | (y == 1))), "y must be binary")
    epsilon = float(RECIPE["probability_eps"])
    pf_log = pf.clamp(epsilon, 1.0 - epsilon)
    ph_log = ph.clamp(epsilon, 1.0 - epsilon)
    target = y.float()
    b_f = -(target * pf_log.log() + (1.0 - target) * (1.0 - pf_log).log())
    b_h = -(target * ph_log.log() + (1.0 - target) * (1.0 - ph_log).log())
    useful = (b_f + float(RECIPE["delta"]) <= b_h).detach()
    return (useful * (pf - ph)).detach(), useful


def gather_features(
    h64: torch.Tensor, ph: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    """Gather and normalize only requested voxels; never build dense 65C data."""
    require(h64.ndim == 5 and h64.shape[1] == 64,
            "h64 must have shape [B,64,D,H,W]")
    ph = _spatial(ph, "ph")
    require(h64.shape[0] == ph.shape[0] and tuple(h64.shape[2:]) == tuple(ph.shape[1:]),
            "h64 and ph geometry differs")
    require(isinstance(indices, torch.Tensor) and indices.ndim == 1,
            "indices must be a flat one-dimensional Tensor")
    require(not indices.is_floating_point(), "indices must be integer")
    indices = indices.to(device=h64.device, dtype=torch.long)
    spatial_count = ph[0].numel()
    total = ph.numel()
    if indices.numel():
        require(bool(torch.all((indices >= 0) & (indices < total))), "feature index out of range")
    batch_index = torch.div(indices, spatial_count, rounding_mode="floor")
    local_index = indices.remainder(spatial_count)
    flat_h = h64.reshape(h64.shape[0], 64, spatial_count)
    selected_h = flat_h[batch_index, :, local_index].float()
    selected_h = selected_h / (
        selected_h.square().mean(dim=1, keepdim=True) + float(RECIPE["rms_eps"])
    ).sqrt()
    selected_p = ph.reshape(ph.shape[0], spatial_count)[batch_index, local_index].float()
    return torch.cat((selected_h, selected_p[:, None]), dim=1)


def _project_correction(
    projector: nn.Module,
    h64: torch.Tensor,
    ph: torch.Tensor,
    chunk_voxels: int,
    cues: torch.Tensor | None = None,
) -> torch.Tensor:
    require(isinstance(chunk_voxels, int) and chunk_voxels > 0, "chunk_voxels must be positive")
    require(h64.ndim == 5 and h64.shape[1] == 64 and
            (h64.shape[0], *h64.shape[2:]) == tuple(ph.shape), "Dense feature geometry differs")
    # Dense chunks are consecutive within one case. Slicing preserves the
    # same [voxel,channel] values while avoiding 64 CUDA index validations,
    # integer quotient/remainder kernels, and host synchronizations per patch.
    spatial = ph[0].numel()
    flat_h = h64.reshape(h64.shape[0], 64, spatial)
    flat_p = ph.reshape(ph.shape[0], spatial)
    flat_cues = cues.reshape(cues.shape[0], 8, spatial) if cues is not None else None
    pieces = []
    for batch in range(h64.shape[0]):
        for start in range(0, spatial, chunk_voxels):
            stop = min(start + chunk_voxels, spatial)
            selected = flat_h[batch, :, start:stop].T.contiguous().float()
            selected = selected / (selected.square().mean(1, keepdim=True) + float(RECIPE["rms_eps"])).sqrt()
            phi = torch.cat((selected, flat_p[batch, start:stop].float()[:, None]), 1)
            selected_cues = (flat_cues[batch, :, start:stop].T.contiguous().float()
                             if flat_cues is not None else None)
            value = projector(phi) if selected_cues is None else projector(phi, selected_cues)
            require(value.shape == (stop - start, 1), "projector must return [N,1]")
            pieces.append(value.squeeze(-1).float())
    return torch.cat(pieces, dim=0).reshape_as(ph) if pieces else ph.float().clone()


def _project_correction_reference(
    projector: nn.Module,
    h64: torch.Tensor,
    ph: torch.Tensor,
    chunk_voxels: int,
    cues: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent bounded reference; materializes at most one [chunk,65]."""
    require(isinstance(chunk_voxels, int) and chunk_voxels > 0, "chunk_voxels must be positive")
    batch_size, _, depth, height, width = h64.shape
    spatial_count = depth * height * width
    total = batch_size * spatial_count
    flat_h = h64.reshape(batch_size, 64, spatial_count)
    flat_p = ph.reshape(batch_size, spatial_count)
    flat_cues = cues.reshape(batch_size, 8, spatial_count) if cues is not None else None
    pieces = []
    for start in range(0, total, chunk_voxels):
        stop = min(start + chunk_voxels, total)
        index = torch.arange(start, stop, device=h64.device, dtype=torch.long)
        batch_index = torch.div(index, spatial_count, rounding_mode="floor")
        local_index = index.remainder(spatial_count)
        selected = flat_h[batch_index, :, local_index].float()
        normalized = selected / (
            selected.square().sum(dim=1, keepdim=True) / 64.0 + float(RECIPE["rms_eps"])
        ).sqrt()
        phi = torch.cat((normalized, flat_p[batch_index, local_index].float()[:, None]), dim=1)
        selected_cues = (flat_cues[batch_index, :, local_index].float()
                         if flat_cues is not None else None)
        value = projector(phi) if selected_cues is None else projector(phi, selected_cues)
        require(value.shape == (stop - start, 1), "projector must return [N,1]")
        pieces.append(value.squeeze(-1).float())
    return torch.cat(pieces, dim=0).reshape_as(ph) if pieces else ph.float().clone()


def projected_target(
    projector: nn.Module,
    h64: torch.Tensor,
    ph: torch.Tensor,
    chunk_voxels: int = 65536,
    backend: str = "optimized",
    valid: torch.Tensor | None = None,
    cues: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Create detached q with two independently implemented bounded paths."""
    ph = _spatial(ph, "ph").float()
    require(backend in ("optimized", "reference"), "unknown projector backend")
    if cues is not None:
        require(isinstance(cues, torch.Tensor) and cues.ndim == 5 and cues.shape[1] == 8
                and (cues.shape[0], *cues.shape[2:]) == tuple(ph.shape),
                "dense cues must have shape [B,8,D,H,W]")
        cues = cues.float().detach()
        require(bool(torch.isfinite(cues).all()), "dense cues must be finite")
    correction = (_project_correction_reference(projector, h64, ph, chunk_voxels, cues)
                  if backend == "reference"
                  else _project_correction(projector, h64, ph, chunk_voxels, cues))
    raw = ph + correction
    epsilon = float(RECIPE["probability_eps"])
    low, high = raw < epsilon, raw > 1.0 - epsilon
    stats_mask = torch.ones_like(low) if valid is None else _spatial(valid, "valid").to(torch.bool)
    require(stats_mask.shape == ph.shape, "valid and probability geometry differs")
    denominator = int(stats_mask.sum().item())
    clipped = int(((low | high) & stats_mask).sum().item())
    q = raw.clamp(epsilon, 1.0 - epsilon).detach()
    stats = {
        "valid_voxels": denominator,
        "clip_low_voxels": int((low & stats_mask).sum().item()),
        "clip_high_voxels": int((high & stats_mask).sum().item()),
        "clipped_voxels": clipped,
        "clip_fraction": float(clipped / denominator) if denominator else 0.0,
        "correction_min": float(correction.detach().min().item()) if correction.numel() else 0.0,
        "correction_max": float(correction.detach().max().item()) if correction.numel() else 0.0,
    }
    return q, stats


def _draw_uniform(index: torch.Tensor, count: int, generator: torch.Generator | None) -> torch.Tensor:
    require(index.numel() > 0, "cannot draw from an empty stratum")
    random_device = index.device if generator is None else torch.device(generator.device)
    choice = torch.randint(index.numel(), (count,), generator=generator, device=random_device).to(index.device)
    return index[choice]


def _priority_maps(
    y: torch.Tensor,
    rescue_ids: torch.Tensor | None,
    hard_ids: torch.Tensor | None,
    rescue_priority: bool,
    hard_priority: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate optional priority maps without changing the flag-off path.

    ``rescue_ids`` is a Boolean voxel map despite its historical name;
    ``hard_ids`` is an integer component map over semantic background.
    """
    require(type(rescue_priority) is bool and type(hard_priority) is bool,
            "priority flags must be Boolean")
    rescue = None
    if rescue_ids is not None:
        rescue = _spatial(rescue_ids, "rescue_ids")
        require(rescue.shape == y.shape and rescue.dtype == torch.bool,
                "rescue_ids must be a Boolean voxel map matching y")
        rescue = rescue.to(device=y.device)
    hard = None
    if hard_ids is not None:
        hard = _spatial(hard_ids, "hard_ids")
        require(hard.shape == y.shape and
                (not hard.is_floating_point() or bool(torch.equal(hard, hard.round()))),
                "hard_ids must be an integer component map matching y")
        hard = hard.to(device=y.device, dtype=torch.long)
        require(bool(torch.all(hard >= 0)), "hard_ids must be nonnegative")
    require(not rescue_priority or rescue is not None,
            "rescue_priority requires the Boolean rescue_ids voxel map")
    require(not hard_priority or hard is not None,
            "hard_priority requires the integer hard_ids map")
    return rescue, hard


def sample_measure(
    y: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    count: int = 8192,
    generator: torch.Generator | None = None,
    rescue_ids: torch.Tensor | None = None,
    hard_ids: torch.Tensor | None = None,
    rescue_priority: bool = False,
    hard_priority: bool = False,
) -> torch.Tensor:
    """Sample the exact B=1 case/component/background projector measure."""
    y, ids, valid = _geometry(y, ids, valid)
    require(y.shape[0] == 1, "projector measure sampling requires B=1")
    require(isinstance(count, int) and count > 0, "count must be positive")
    rescue, hard = _priority_maps(y, rescue_ids, hard_ids, rescue_priority, hard_priority)
    flat_y, flat_ids, flat_valid = y.reshape(-1), ids.reshape(-1), valid.reshape(-1)
    positive = flat_valid & (flat_y == 1) & (flat_ids > 0)
    background = flat_valid & (flat_y == 0)
    component_ids = torch.unique(flat_ids[positive], sorted=True)
    background_index = torch.nonzero(background, as_tuple=False).flatten()
    has_positive, has_background = component_ids.numel() > 0, background_index.numel() > 0
    require(has_positive or has_background,
            "projector measure has neither represented positive components nor semantic background")

    n_positive = count // 2 if has_positive and has_background else (count if has_positive else 0)
    n_background = count - n_positive
    draws = []
    if n_positive:
        random_device = component_ids.device if generator is None else torch.device(generator.device)
        if rescue_priority:
            flat_rescue = rescue.reshape(-1)
            weights = torch.ones(component_ids.numel(), dtype=torch.float32, device=component_ids.device)
            for component_index, component in enumerate(component_ids):
                if bool((positive & (flat_ids == component) & flat_rescue).any()):
                    weights[component_index] = 2.0
            choices = torch.multinomial(weights.to(random_device), n_positive, replacement=True,
                                       generator=generator).to(component_ids.device)
        else:
            # Keep the prior randint draw exactly when rescue priority is off.
            choices = torch.randint(component_ids.numel(), (n_positive,), generator=generator,
                                    device=random_device).to(component_ids.device)
        selected_components = component_ids[choices]
        positive_draws = torch.empty(n_positive, dtype=torch.long, device=y.device)
        for component in component_ids:
            slots = torch.nonzero(selected_components == component, as_tuple=False).flatten()
            if slots.numel():
                support = torch.nonzero(positive & (flat_ids == component), as_tuple=False).flatten()
                positive_draws[slots] = _draw_uniform(support, slots.numel(), generator)
        draws.append(positive_draws)
    if n_background:
        if hard_priority:
            flat_hard = hard.reshape(-1)
            hard_support = background & (flat_hard > 0)
            hard_components = torch.unique(flat_hard[hard_support], sorted=True)
            if hard_components.numel():
                n_uniform = n_background // 2
                n_macro = n_background - n_uniform
                background_draws = [_draw_uniform(background_index, n_uniform, generator)] if n_uniform else []
                random_device = (hard_components.device if generator is None
                                 else torch.device(generator.device))
                chosen = hard_components[torch.randint(
                    hard_components.numel(), (n_macro,), generator=generator,
                    device=random_device).to(hard_components.device)]
                macro_draws = torch.empty(n_macro, dtype=torch.long, device=y.device)
                for component in hard_components:
                    slots = torch.nonzero(chosen == component, as_tuple=False).flatten()
                    if slots.numel():
                        support = torch.nonzero(hard_support & (flat_hard == component),
                                                as_tuple=False).flatten()
                        macro_draws[slots] = _draw_uniform(support, slots.numel(), generator)
                background_draws.append(macro_draws)
                draws.append(torch.cat(background_draws))
            else:
                draws.append(_draw_uniform(background_index, n_background, generator))
        else:
            # Keep the prior single uniform draw exactly when priority is off.
            draws.append(_draw_uniform(background_index, n_background, generator))
    return torch.cat(draws)


def _present_case_means(values: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor):
    """Yield case means under R; orphan foreground belongs to no auxiliary stratum."""
    for batch in range(y.shape[0]):
        strata = []
        positive = valid[batch] & (y[batch] == 1) & (ids[batch] > 0)
        components = torch.unique(ids[batch][positive], sorted=True)
        if components.numel():
            lesion_means = [values[batch][positive & (ids[batch] == component)].mean()
                            for component in components]
            strata.append(torch.stack(lesion_means).mean())
        background = valid[batch] & (y[batch] == 0)
        if bool(background.any()):
            strata.append(values[batch][background].mean())
        if strata:
            yield torch.stack(strata).mean()


def measure_mean(values: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact equal-case, equal-stratum, equal-component reduction R."""
    y, ids, valid = _geometry(y, ids, valid)
    values = _spatial(values, "values").float()
    require(values.shape == y.shape, "values and target geometry differs")
    cases = list(_present_case_means(values, y, ids, valid))
    require(bool(cases), "measure has no represented positive or background stratum")
    return torch.stack(cases).mean()


def _active_case_mean(
    d: torch.Tensor, active: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor, batch: int,
    rescue: torch.Tensor | None = None, hard: torch.Tensor | None = None,
    rescue_priority: bool = False, hard_priority: bool = False,
) -> torch.Tensor | None:
    strata = []
    positive = valid[batch] & (y[batch] == 1) & (ids[batch] > 0)
    components, inverse = torch.unique(ids[batch][positive], sorted=True, return_inverse=True)
    if components.numel():
        active_positive = active[batch][positive]
        sums = torch.zeros(components.numel(), device=d.device, dtype=d.dtype)
        counts = torch.zeros_like(sums)
        sums.scatter_add_(0, inverse, d[batch][positive] * active_positive.to(d.dtype))
        counts.scatter_add_(0, inverse, active_positive.to(d.dtype))
        # clamp_min(1) retains zero-active components as exact zeros.
        component_means = sums / counts.clamp_min(1.0)
        if rescue_priority:
            rescue_counts = torch.zeros_like(sums)
            rescue_counts.scatter_add_(0, inverse, rescue[batch][positive].to(d.dtype))
            weights = torch.where(rescue_counts > 0, 2.0, 1.0)
            strata.append((component_means * weights).sum() / weights.sum())
        else:
            strata.append(component_means.mean())
    background = valid[batch] & (y[batch] == 0)
    if bool(background.any()):
        selected = background & active[batch]
        all_background = d[batch][selected].sum() / max(1, int(selected.sum().item()))
        if hard_priority:
            hard_support = background & (hard[batch] > 0)
            components, inverse = torch.unique(hard[batch][hard_support], sorted=True,
                                                return_inverse=True)
            if components.numel():
                active_hard = active[batch][hard_support]
                sums = torch.zeros(components.numel(), device=d.device, dtype=d.dtype)
                counts = torch.zeros_like(sums)
                sums.scatter_add_(0, inverse, d[batch][hard_support] * active_hard.to(d.dtype))
                counts.scatter_add_(0, inverse, active_hard.to(d.dtype))
                macro_hard = (sums / counts.clamp_min(1.0)).mean()
                strata.append(0.5 * all_background + 0.5 * macro_hard)
            else:
                strata.append(all_background)
        else:
            strata.append(all_background)
    return torch.stack(strata).mean() if strata else None


def _active_case_mean_reference(
    d: torch.Tensor, active: torch.Tensor, y: torch.Tensor, ids: torch.Tensor, valid: torch.Tensor, batch: int,
    rescue: torch.Tensor | None = None, hard: torch.Tensor | None = None,
    rescue_priority: bool = False, hard_priority: bool = False,
) -> torch.Tensor | None:
    """Simple mask-based reference for the optimized scatter reduction."""
    strata = []
    positive = valid[batch] & (y[batch] == 1) & (ids[batch] > 0)
    components = torch.unique(ids[batch][positive], sorted=True)
    if components.numel():
        component_values, component_weights = [], []
        for component in components:
            selected = positive & (ids[batch] == component) & active[batch]
            component_values.append(d[batch][selected].sum() / max(1, int(selected.sum().item())))
            component_weights.append(2.0 if rescue_priority and
                                     bool((positive & (ids[batch] == component) & rescue[batch]).any())
                                     else 1.0)
        values = torch.stack(component_values)
        weights = values.new_tensor(component_weights)
        strata.append((values * weights).sum() / weights.sum())
    background = valid[batch] & (y[batch] == 0)
    if bool(background.any()):
        selected = background & active[batch]
        all_background = d[batch][selected].sum() / max(1, int(selected.sum().item()))
        if hard_priority:
            hard_support = background & (hard[batch] > 0)
            hard_components = torch.unique(hard[batch][hard_support], sorted=True)
            if hard_components.numel():
                hard_values = []
                for component in hard_components:
                    selected_hard = hard_support & (hard[batch] == component) & active[batch]
                    hard_values.append(d[batch][selected_hard].sum() /
                                       max(1, int(selected_hard.sum().item())))
                strata.append(0.5 * all_background + 0.5 * torch.stack(hard_values).mean())
            else:
                strata.append(all_background)
        else:
            strata.append(all_background)
    return torch.stack(strata).mean() if strata else None


def protected_kl(
    logits: torch.Tensor,
    q: torch.Tensor,
    y: torch.Tensor,
    ids: torch.Tensor,
    valid: torch.Tensor,
    backend: str = "optimized",
    rescue_ids: torch.Tensor | None = None,
    hard_ids: torch.Tensor | None = None,
    rescue_priority: bool = False,
    hard_priority: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Detached class-directed Bernoulli KL with exact component reduction."""
    require(backend in ("optimized", "reference"), "unknown protected-KL backend")
    require(logits.ndim == 5 and logits.shape[1] == 2, "logits must be [B,2,D,H,W]")
    y, ids, valid = _geometry(y, ids, valid)
    q = _spatial(q, "q").float().detach()
    require(q.shape == y.shape and logits.shape[0] == y.shape[0]
            and tuple(logits.shape[2:]) == tuple(y.shape[1:]), "loss geometry differs")
    rescue, hard = _priority_maps(y, rescue_ids, hard_ids, rescue_priority, hard_priority)
    require(bool(torch.all(torch.isfinite(q))) and bool(torch.all((q > 0) & (q < 1))),
            "q must be finite and strictly inside (0,1)")
    margin = logits[:, 1].float() - logits[:, 0].float()
    p = margin.sigmoid()
    direction = (2.0 * y.float() - 1.0) * (q - p.detach())
    active = ((direction > 0) & valid).detach()
    entropy = -(q * q.log() + (1.0 - q) * (1.0 - q).log())
    d = F.binary_cross_entropy_with_logits(margin, q, reduction="none") - entropy

    # Both paths intentionally implement the same formula differently enough
    # for numerical cross-checks. The reference path enumerates components in
    # Python; the optimized path shares the vectorized helper.
    case_values = []
    if backend == "reference":
        for batch in range(y.shape[0]):
            value = _active_case_mean_reference(
                d, active, y, ids, valid, batch, rescue, hard,
                rescue_priority, hard_priority)
            if value is not None:
                case_values.append(value)
    else:
        case_values = [value for batch in range(y.shape[0])
                       if (value := _active_case_mean(
                           d, active, y, ids, valid, batch, rescue, hard,
                           rescue_priority, hard_priority)) is not None]
    loss = torch.stack(case_values).mean() if case_values else margin.sum() * 0.0

    represented = valid & (y == 1) & (ids > 0)
    orphan = valid & (y == 1) & (ids <= 0)
    outside = valid & (y == 0) & (ids > 0)
    stats = {
        "eligible_components": int(sum(torch.unique(ids[b][represented[b]]).numel()
                                           for b in range(y.shape[0]))),
        "active_voxels": int(active.sum().item()),
        "active_positive_voxels": int((active & represented).sum().item()),
        "active_background_voxels": int((active & valid & (y == 0)).sum().item()),
        "semantic_foreground_voxels": int((valid & (y == 1)).sum().item()),
        "id_covered_foreground_voxels": int(represented.sum().item()),
        "semantic_fg_without_native_id": int(orphan.sum().item()),
        "id_outside_semantic": int(outside.sum().item()),
    }
    if rescue is not None or hard is not None or rescue_priority or hard_priority:
        stats.update({
            "rescue_priority": rescue_priority,
            "hard_priority": hard_priority,
            "rescue_components": int(sum(
                torch.unique(ids[b][represented[b] & rescue[b]]).numel()
                for b in range(y.shape[0]))) if rescue is not None else 0,
            "hard_components": int(sum(
                torch.unique(hard[b][valid[b] & (y[b] == 0) & (hard[b] > 0)]).numel()
                for b in range(y.shape[0]))) if hard is not None else 0,
        })
    return loss, stats


def _resize_nearest(tensor: torch.Tensor, spatial_shape: Iterable[int]) -> torch.Tensor:
    return F.interpolate(tensor[:, None].float(), size=tuple(spatial_shape), mode="nearest")[:, 0]


def segmentation_loss(outputs, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Explicit CRPD two-class CE plus foreground soft Dice."""
    y = _spatial(y, "y")
    valid = _spatial(valid, "valid").to(torch.bool)
    require(y.shape == valid.shape and bool(torch.all((y == 0) | (y == 1))),
            "segmentation target/valid contract failed")
    sequence = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
    require(len(sequence) in (1, 3), "segmentation network must return one or three logits tensors")
    weights = [1.0] if len(sequence) == 1 else list(RECIPE["deep_supervision"])
    # A dense FP16 sum can overflow even when every logit is finite. A
    # single FP32 element gives the same graph-connected zero without a
    # volume-sized reduction (and keeps the disabled head in autograd).
    total = sequence[0].reshape(-1)[0].float() * 0.0
    for index, (logits, weight) in enumerate(zip(sequence, weights)):
        require(logits.ndim == 5 and logits.shape[0] == y.shape[0] and logits.shape[1] == 2,
                f"segmentation output {index} has invalid shape")
        if weight == 0:
            total = total + logits.reshape(-1)[0].float() * 0.0
            continue
        target = y if tuple(logits.shape[2:]) == tuple(y.shape[1:]) else _resize_nearest(y, logits.shape[2:]).long()
        mask = valid if tuple(logits.shape[2:]) == tuple(valid.shape[1:]) else _resize_nearest(valid, logits.shape[2:]).bool()
        require(bool(mask.any()), f"segmentation output {index} has no valid voxels")
        safe_target = torch.where(mask, target.long(), torch.zeros_like(target, dtype=torch.long))
        ce = F.cross_entropy(logits.float(), safe_target, reduction="none")[mask].mean()
        probability = fg_prob(logits)
        target_f, mask_f = target.float(), mask.float()
        intersection = (probability * target_f * mask_f).sum()
        denominator = (probability * mask_f).sum() + (target_f * mask_f).sum()
        dice = 1.0 - (2.0 * intersection + float(RECIPE["dice_smooth"])) / (
            denominator + float(RECIPE["dice_smooth"])
        )
        total = total + float(weight) * (ce + dice)
    return total


def kd_weight(epoch: int) -> float:
    require(isinstance(epoch, int) and epoch >= 0, "epoch must be a nonnegative integer")
    if epoch < int(RECIPE["warmup_epochs"]):
        return 0.0
    return float(RECIPE["lambda_max"]) * min(
        1.0, (epoch - int(RECIPE["warmup_epochs"]) + 1) / float(RECIPE["ramp_epochs"])
    )


__all__ = [
    "ResidualProjector", "fg_prob", "useful_residual", "gather_features",
    "projected_target", "sample_measure", "measure_mean", "protected_kl",
    "segmentation_loss", "kd_weight",
]
