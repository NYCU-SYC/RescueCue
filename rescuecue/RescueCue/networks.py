"""Strict archived CRPD network construction and non-invasive H readout."""
from __future__ import annotations

import copy
import functools

import torch
from torch import nn

from .contract import (CHANNELS, VIEW_INDICES, load_archived_plans,
                       require, validate_plans)


def _unwrap(network: nn.Module) -> nn.Module:
    model = network.module if hasattr(network, "module") else network
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def _canonical(value):
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, type):
        return value.__module__ + "." + value.__qualname__
    return value


def _callable_signature(value):
    if isinstance(value, functools.partial):
        return {"partial": _callable_signature(value.func),
                "args": _canonical(value.args), "keywords": _canonical(value.keywords or {})}
    if isinstance(value, str):
        return value
    module, qualname = getattr(value, "__module__", None), getattr(value, "__qualname__", None)
    require(isinstance(module, str) and isinstance(qualname, str), "Resolved callable lacks stable identity")
    return module + "." + qualname


def _architecture_signature(configuration):
    raw = configuration.configuration
    return {
        "class": configuration.network_arch_class_name,
        "architecture": _canonical(configuration.network_arch_init_kwargs),
        "requires_import": _canonical(configuration.network_arch_init_kwargs_req_import),
        "preprocessor": _callable_signature(configuration.preprocessor_class),
        "spacing": list(map(float, configuration.spacing)),
        "patch_size": list(map(int, configuration.patch_size)),
        "resampling_data": _callable_signature(configuration.resampling_fn_data),
        "resampling_data_kwargs": _canonical(raw.get("resampling_fn_data_kwargs")),
        "resampling_seg": _callable_signature(configuration.resampling_fn_seg),
        "resampling_seg_kwargs": _canonical(raw.get("resampling_fn_seg_kwargs")),
    }


def _network_operator_signature(configuration):
    """Fields that determine the instantiated network and its prediction resampler.

    Historical Shared metadata (dataset/data identifier, nominal spacing, and
    preprocessor class) is not rewritten. Exact canonical plan identity is
    checked separately before these resolved operators are compared.
    """
    signature = _architecture_signature(configuration)
    signature.pop("preprocessor")
    signature.pop("spacing")
    return signature


def _configuration(plans):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    return PlansManager(copy.deepcopy(plans)).get_configuration("3d_fullres")


def model_plans_for_view(view="student"):
    """Topology-only plans; never use their historical spacing to transform data.

    Dataset498 data geometry lives in case_geometry and geometry_contract.
    The Full variant changes only the number of per-channel normalization entries.
    """
    require(view in CHANNELS, "Unknown network view")
    plans = load_archived_plans()
    if view == "full":
        cfg = plans["configurations"]["3d_fullres"]
        cfg["normalization_schemes"] = ["ZScoreNormalization"] * 3
        cfg["use_mask_for_norm"] = [False] * 3
    validate_network_plans(plans, view)
    return plans


def validate_network_plans(plans, view="student"):
    """Validate topology-only model plans; per-case data geometry is independent."""
    require(view in CHANNELS, "Unknown network view")
    archived = load_archived_plans()
    if view == "student":
        validate_plans(plans)
    elif view == "shared":
        # A new two-channel Teacher must be trained for the new Dataset498
        # release.  Its complete plans are cryptographically bound by its new
        # READY bundle; historical Shared plans/checkpoints are not accepted.
        require(isinstance(plans, dict), "Dataset498 Shared Teacher plans missing")
    source, target = _configuration(plans), _configuration(archived)
    require(source.configuration.get("batch_size") == 1, "Geometry A preserves batch1 for every view")
    if view == "full":
        # New Full Teacher plans come from this release and are locked in the
        # manifest and Teacher READY receipt, never from the legacy asset.
        require(_network_operator_signature(source) == _network_operator_signature(target),
                "Full Teacher topology, patch or prediction resampler differs from the Student backbone")
    elif view == "shared":
        require(_network_operator_signature(source) == _network_operator_signature(target),
                "Legacy Shared network topology, patch, or prediction resampler differs")
    else:
        require(_architecture_signature(source) == _architecture_signature(target),
                "Resolved network architecture, patch, preprocessing, or spacing differs")
    expected_channels = len(CHANNELS[view])
    require(list(source.normalization_schemes) == ["ZScoreNormalization"] * expected_channels
            and list(source.use_mask_for_norm) == [False] * expected_channels,
            f"{view} normalization must be per-channel unmasked ZScore for {expected_channels} channels")
    require(plans.get("transpose_forward") == archived.get("transpose_forward")
            and plans.get("transpose_backward") == archived.get("transpose_backward"),
            "Network axis convention differs from the Student backbone")
    return source


def build_network(plans=None, device="cpu", deep_supervision=True, view="student") -> nn.Module:
    """Build a strict Full-3C or Shared/Student-2C two-logit PlainConvUNet."""
    require(view in CHANNELS, "Unknown network view")
    require(view != "full" or plans is not None, "Full network construction requires explicit Dataset498 3C plans")
    plans = load_archived_plans() if plans is None else plans
    # ConfigurationManager upgrades legacy plans in-place. Preserve the exact
    # hash-bound input object and perform conversion on a private copy.
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    configuration = validate_network_plans(plans, view)
    require(configuration.network_arch_class_name.endswith(".PlainConvUNet"),
            "Archived configuration did not resolve to PlainConvUNet")
    architecture = configuration.network_arch_init_kwargs
    require(architecture["n_stages"] == 4
            and list(architecture["features_per_stage"]) == [64, 128, 256, 512]
            and list(map(list, architecture["strides"])) == [[1, 1, 1], [1, 2, 2], [2, 2, 2], [1, 2, 2]]
            and list(map(list, architecture["kernel_sizes"])) == [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3]],
            "Resolved archived network architecture differs from the CRPD contract")
    network = nnUNetTrainer.build_network_architecture(
        configuration.network_arch_class_name,
        copy.deepcopy(configuration.network_arch_init_kwargs),
        configuration.network_arch_init_kwargs_req_import,
        len(CHANNELS[view]),
        2,
        bool(deep_supervision),
    )
    require(hasattr(network, "decoder") and hasattr(network.decoder, "seg_layers"),
            "PlainConvUNet decoder segmentation heads are unavailable")
    network.decoder.deep_supervision = bool(deep_supervision)
    final_head = network.decoder.seg_layers[-1]
    require(getattr(final_head, "in_channels", None) == 64
            and getattr(final_head, "out_channels", None) == 2,
            "Finest decoder head is not the required 64-to-2 readout")
    return network.to(torch.device(device))


def select_view(data, view):
    """Select the immutable view from paired [T1,T2,T1c] tensors."""
    require(view in VIEW_INDICES, "Unknown paired-data view")
    require(hasattr(data, "ndim") and data.ndim in (4, 5), "Paired data must be [C,D,H,W] or [B,C,D,H,W]")
    channel_axis = 0 if data.ndim == 4 else 1
    require(data.shape[channel_axis] == 3, "Prepared paired data must be ordered [T1,T2,T1c]")
    indices = VIEW_INDICES[view]
    return data[indices] if data.ndim == 4 else data[:, indices]


def network_input_channels(network):
    model = _unwrap(network)
    first = next((module for module in model.modules() if isinstance(module, nn.Conv3d)), None)
    require(first is not None and first.in_channels in (2, 3), "Teacher input layer is unavailable")
    return int(first.in_channels)


def teacher_forward(network: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return finest logits and their existing 64-channel pre-head feature."""
    expected_channels = network_input_channels(network)
    require(isinstance(x, torch.Tensor) and x.ndim == 5 and x.shape[1] == expected_channels,
            f"Teacher input must have shape [B,{expected_channels},D,H,W]")
    model = _unwrap(network)
    require(hasattr(model, "decoder") and hasattr(model.decoder, "seg_layers")
            and len(model.decoder.seg_layers) > 0,
            "Teacher lacks the archived decoder segmentation heads")
    final_head = model.decoder.seg_layers[-1]
    require(getattr(final_head, "in_channels", None) == 64,
            "Teacher final decoder feature does not have 64 channels")
    captured = []

    def capture(_module, inputs):
        require(len(inputs) == 1 and isinstance(inputs[0], torch.Tensor),
                "Unexpected final segmentation-head input")
        captured.append(inputs[0])

    handle = final_head.register_forward_pre_hook(capture)
    try:
        output = network(x)
    finally:
        handle.remove()
    require(len(captured) == 1, "Finest decoder feature was not captured exactly once")
    finest = output[0] if isinstance(output, (list, tuple)) else output
    feature = captured[0]
    require(finest.ndim == 5 and finest.shape[1] == 2,
            "Teacher finest logits must have shape [B,2,D,H,W]")
    require(feature.ndim == 5 and feature.shape[1] == 64
            and feature.shape[0] == finest.shape[0]
            and tuple(feature.shape[2:]) == tuple(finest.shape[2:]),
            "Teacher feature/logit geometry differs")
    return finest, feature


def freeze(network: nn.Module) -> nn.Module:
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


__all__ = ["build_network", "select_view", "teacher_forward", "freeze",
           "network_input_channels", "validate_network_plans"]
