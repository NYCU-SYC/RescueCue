"""Strict CRPD Student-only export and native-space prediction.

This module deliberately has no dependency on the CRPD training or data
modules. A deployment export contains one two-channel Student, the immutable
archived plans, and enough non-sensitive schema information to reproduce the
fixed inference operator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .contract import (
    CHANNELS,
    DATA_POLICY,
    recipe_for,
    EPOCHS,
    PLANS_SHA256,
    RECIPE,
    STEPS_PER_EPOCH,
    TOTAL_STEPS,
    atomic_json,
    atomic_torch_save,
    file_sha,
    json_hash,
    require,
    source_hashes,
    validate_plans,
    method_config,
    geometry_contract,
)
from .modality_layout import layout_binding

EXPORT_SCHEMA = "crpd-rescuecue-dataset498-combined3-student-only-v6-geometryA"
CONFIGURATION = "3d_fullres"
_EXPORT_KEYS = {"schema", "network_weights", "plans", "dataset_json", "metadata"}
_METADATA_KEYS = {
    "scope", "diagnostic_source", "channels", "configuration", "labels", "epoch", "step",
    "applied_steps", "iteration_counting", "completed", "plans_sha256", "plans_json_sha256",
    "dataset_json_sha256", "weights_sha256",
    "source_checkpoint_sha256", "manifest_sha256", "training_source_hashes", "inference",
    "data_policy", "layout_binding", "geometry_contract", "formal_basis", "method", "mining_sha256",
}
_FORMAL_BASIS = "completed_fixed_budget_in_this_method"
_DATASET_JSON = {
    "channel_names": {"0": "T1", "1": "T2"},
    "labels": {"background": 0, "tumor": 1},
    "file_ending": ".nii.gz",
}


def _torch_load(path: Path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


# Pinned source manifests are accepted only for Student inference and re-export.
_ORIGINAL_SOURCES = "ecddc3b41512d8e31fc4ae8c9ee446e63d28483e1a67610aaaf1c66282fb058e"
_SAMPLING_SOURCES = "c4f6099a35e86a447a7765d634d1629b7bb03d982fef88289d722b6439c4623b"
_FULL_FIELD_SOURCES = "020648c22b67161cb0a7da232e5be90fa4ed264f77f82db17a554edf7126c9d3"
_CROPPED_SOURCES = "e46b7e482a3f83da51e827e9d94738c7bd105289bb159ed05789188dddef8227"
_CROPPED_PLANS = "503e7e66e9294777f777ad5b9eae937a92f49493caff73f455f1ffea6ee10965"


def _cropped_geometry():
    from .preprocessing.default_preprocessor import CROPPED_POLICY, CROPPED_SPACING
    return {"schema": "rescuecue-crop-geometry-v1", "policy": CROPPED_POLICY,
            "model_plans_sha256": PLANS_SHA256, "prepared_data_plans_sha256": _CROPPED_PLANS,
            "shape_policy": "precontrast_nonzero_crop", "spacing_zyx": list(CROPPED_SPACING),
            "patch_size": [16, 512, 512], "batch_size": 1}


def _student_geometry(sources):
    return _cropped_geometry() if json_hash(sources) == _CROPPED_SOURCES else geometry_contract()


def _student_recipe(sources, policy):
    """Check the exact training policy without changing the provenance of a saved model."""
    from .contract import local_policy
    require(isinstance(sources, dict) and isinstance(policy, dict), "Invalid Student metadata")
    if sources == source_hashes():
        return recipe_for(policy)
    snapshot = json_hash(sources)
    require(snapshot in (_ORIGINAL_SOURCES, _SAMPLING_SOURCES, _FULL_FIELD_SOURCES, _CROPPED_SOURCES),
            "Unknown Student source manifest")
    local = "split_sha256" in policy
    base = local_policy(policy["split_sha256"]) if local else DATA_POLICY
    if snapshot == _CROPPED_SOURCES:
        geometry = _cropped_geometry()
        expected = dict(base, spatial_preprocessing=geometry["policy"], geometry_schema=geometry["schema"],
                        prepared_data_plans_sha256=_CROPPED_PLANS, effective_spacing=geometry["spacing_zyx"])
        require(policy == expected, "Archived Student policy changed")
        return dict(recipe_for(base), data_policy=policy)
    if local:
        expected = dict(base, teacher_pretraining="user_supplied_with_declared_roster")
    else:
        expected = dict(base, monitor_split="U", monitor_is_out_of_fit=False)
        if snapshot == _ORIGINAL_SOURCES:
            expected["identity_scope"] = "exploratory_proxy"
    require(policy == expected, "Archived Student policy changed")
    return dict(RECIPE, data_policy=policy, teacher_initialization_seed=None,
                teacher_initialization_policy="external_unknown_not_matched",
                student_seeds=[17, 29, 43] if snapshot == _ORIGINAL_SOURCES else [17])


def _hex_digest(value, name: str) -> str:
    require(isinstance(value, str) and len(value) == 64 and
            all(character in "0123456789abcdef" for character in value),
            f"{name} must be a lowercase SHA-256 digest")
    return value


def _weights_sha(weights: Mapping[str, torch.Tensor]) -> str:
    require(isinstance(weights, Mapping) and bool(weights), "Student weights must be a nonempty mapping")
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        require(isinstance(name, str) and torch.is_tensor(value), "Invalid Student state entry")
        tensor = value.detach().cpu().contiguous()
        require(bool(torch.isfinite(tensor).all()), f"Non-finite Student weight: {name}")
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes(order="C"))
    return digest.hexdigest()


def _validate_dataset_json(dataset_json: Mapping) -> None:
    require(isinstance(dataset_json, Mapping), "Student dataset schema must be a mapping")
    require(set(dataset_json) == set(_DATASET_JSON), "Student dataset schema has unexpected fields")
    names = dataset_json.get("channel_names", dataset_json.get("modality", {}))
    aliases = {"t1": "T1", "t1w": "T1", "t2": "T2", "t2w": "T2"}
    ordered = [aliases.get(str(names.get(str(index), names.get(index, ""))).lower().replace(" ", ""))
               for index in range(2)]
    require(set(map(str, names.keys())) == {"0", "1"} and ordered == CHANNELS["student"],
            "Deployment input channels must be exactly ordered T1,T2")
    labels = dataset_json.get("labels", {})
    require(labels == _DATASET_JSON["labels"],
            "Deployment requires binary background=0/tumor=1 labels")
    require(dataset_json.get("file_ending", ".nii.gz") == ".nii.gz",
            "CRPD deployment is bound to NIfTI .nii.gz input")


def _validate_probability_resampling(plans: Mapping) -> None:
    configuration = plans["configurations"][CONFIGURATION]
    require(configuration.get("resampling_fn_probabilities") == "resample_data_or_seg_to_shape",
            "Archived probability resampler changed")
    kwargs = configuration.get("resampling_fn_probabilities_kwargs", {})
    require(kwargs.get("is_seg") is False and kwargs.get("order") == 1 and
            kwargs.get("order_z") == 0 and kwargs.get("force_separate_z") in (None, False),
            "CRPD requires probability order=1/order_z=0 with the archived separate-axis rule")


def _validate_weights_against_network(weights: Mapping[str, torch.Tensor], plans: Mapping) -> None:
    from .networks import build_network

    network = build_network(plans=copy.deepcopy(plans), device="cpu", deep_supervision=False)
    expected = network.state_dict()
    require(set(weights) == set(expected), "Student weights contain missing or unexpected parameters")
    for name, reference in expected.items():
        value = weights[name]
        require(torch.is_tensor(value) and value.shape == reference.shape and value.dtype == reference.dtype,
                f"Student weight schema mismatch for {name}")
    network.load_state_dict(dict(weights), strict=True)
    del network, expected


def export_student(checkpoint_path, output, diagnostic: bool = False):
    """Create a sanitized deployment checkpoint from a CRPD Student checkpoint.

    Formal export is admitted only for the completed 125,000-step, epoch-500
    Student produced by this method and bound to its one Shared/projector pair.
    It does not assert out-of-fit or section-35 admission. Short or synthetic
    checkpoints require ``diagnostic=True`` and the resulting export remains
    rejected by prediction unless explicitly allowed.
    """
    checkpoint_path, output = Path(checkpoint_path), Path(output)
    require(checkpoint_path.is_file(), f"Missing Student checkpoint: {checkpoint_path}")
    require(not output.exists(), f"Refusing to overwrite deployment export: {output}")
    checkpoint = _torch_load(checkpoint_path)
    require(isinstance(checkpoint, Mapping) and
            checkpoint.get("schema") == "crpd-rescuecue-dataset498-combined3-training-v6-geometryA",
            "Expected a Full3C CRPD single-rotation training checkpoint")
    require(checkpoint.get("stage") == "student", "Only a Student-stage checkpoint can be exported")
    policy = checkpoint.get("data_policy")
    checkpoint_sources = checkpoint.get("source_hashes")
    expected_recipe = _student_recipe(checkpoint_sources, policy)
    require(checkpoint.get("seed") in expected_recipe["student_seeds"], "Unexpected Student seed")
    require(checkpoint.get("rotation") == 0
            and checkpoint.get("layout_binding") == layout_binding()
            and checkpoint.get("geometry_contract") == _student_geometry(checkpoint_sources),
            "Student checkpoint is not bound to the immutable single-rotation data policy")
    require(type(checkpoint.get("step")) is int and type(checkpoint.get("epoch")) is int,
            "Student checkpoint step/epoch must be integers")
    require(checkpoint["step"] // STEPS_PER_EPOCH == checkpoint["epoch"],
            "Student checkpoint step/epoch counters are inconsistent")
    applied_steps = checkpoint.get("applied_steps")
    iteration_counting = checkpoint.get("iteration_counting")
    require(type(applied_steps) is int and 0 <= applied_steps <= checkpoint["step"],
            "Student checkpoint applied-step count is invalid")
    require(iteration_counting == "successful_optimizer_steps; AMP overflow retries same sample",
            "Student checkpoint iteration-counting contract changed")
    source_diagnostic = checkpoint.get("diagnostic") is True
    method = method_config({"method": checkpoint.get("method", {})})
    require(checkpoint.get("method") == method, "Student checkpoint must record every method switch")
    require(checkpoint.get("ablation_runtime_binding") is None and "ablation_schema" not in checkpoint,
            "Only the RescueCue Student can be exported")
    mining = checkpoint.get("mining_binding")
    mining_sha = _hex_digest(mining.get("sha256"), "mining_sha256") if mining is not None else None
    if diagnostic:
        scope = "diagnostic"
    else:
        require(checkpoint.get("completed") is True and checkpoint["step"] == TOTAL_STEPS and
                checkpoint["epoch"] == EPOCHS and applied_steps == TOTAL_STEPS and not source_diagnostic,
                "Formal export requires a completed non-diagnostic Student with 125000 successful optimizer updates")
        require(checkpoint.get("recipe") == expected_recipe and checkpoint.get("pretraining") == "none" and
                checkpoint.get("trainer_name") == "nnUNetTrainer_CRPD_RescueCuePretrained12KFull3C_20260923" and
                checkpoint.get("injected_test_network") is False,
                "Formal export requires this method's exact recipe, trainer, no pretraining, and native network")
        fitting_cases = checkpoint.get("fitting_cases")
        require(isinstance(fitting_cases, list) and bool(fitting_cases) and
                all(isinstance(case, str) and bool(case) for case in fitting_cases) and
                len(fitting_cases) == len(set(fitting_cases)),
                "Formal export requires a nonempty unique Student fitting roster")
        bindings = checkpoint.get("bank_bindings")
        required_bindings = {"0/shared", "0/projector"}
        require(isinstance(bindings, Mapping) and set(bindings) == required_bindings,
                "Formal export Teacher/Projector bindings differ from the declared arm")
        require(mining_sha is not None, "Formal CRPD-RC export requires its mining binding")
        for binding_name in required_bindings:
            binding = bindings[binding_name]
            require(isinstance(binding, Mapping), f"Invalid formal Student binding: {binding_name}")
            _hex_digest(binding.get("sha256"), f"bank_bindings[{binding_name}].sha256")
        scope = "formal"
    plans = copy.deepcopy(checkpoint.get("plans"))
    validate_plans(plans)
    require(checkpoint.get("plans_sha256") == PLANS_SHA256, "Student checkpoint plans binding changed")
    _validate_probability_resampling(plans)
    weights = checkpoint.get("network_weights")
    require(isinstance(weights, Mapping) and not any(
        token in name.lower() for name in weights for token in ("teacher", "projector", "full_network", "shared_network")
    ), "Student state contains training-only Teacher/projector parameters")
    _validate_weights_against_network(weights, plans)
    manifest_sha = _hex_digest(checkpoint.get("manifest_sha256"), "manifest_sha256")
    dataset_json = copy.deepcopy(_DATASET_JSON)
    export = {
        "schema": EXPORT_SCHEMA,
        "network_weights": {name: value.detach().cpu().clone() for name, value in weights.items()},
        "plans": plans,
        "dataset_json": dataset_json,
        "metadata": {
            "scope": scope,
            "diagnostic_source": source_diagnostic,
            "channels": list(CHANNELS["student"]),
            "configuration": CONFIGURATION,
            "labels": {"background": 0, "tumor": 1},
            "epoch": checkpoint["epoch"],
            "step": checkpoint["step"],
            "applied_steps": applied_steps,
            "iteration_counting": iteration_counting,
            "completed": bool(checkpoint.get("completed")),
            "plans_sha256": PLANS_SHA256,
            "plans_json_sha256": json_hash(plans),
            "dataset_json_sha256": json_hash(dataset_json),
            "weights_sha256": _weights_sha(weights),
            "source_checkpoint_sha256": file_sha(checkpoint_path),
            "manifest_sha256": manifest_sha,
            "training_source_hashes": dict(checkpoint_sources),
            "layout_binding": layout_binding(),
            "geometry_contract": copy.deepcopy(checkpoint["geometry_contract"]),
            "inference": copy.deepcopy(RECIPE["inference"]),
            "data_policy": copy.deepcopy(policy),
            "formal_basis": _FORMAL_BASIS,
            "method": method, "mining_sha256": mining_sha,
        },
    }
    atomic_torch_save(output, export)
    return copy.deepcopy(export["metadata"])


def load_student(export_path, device="cpu", allow_diagnostic: bool = False):
    """Strictly load a sanitized Student export in a clean process."""
    export_path = Path(export_path)
    require(export_path.is_file(), f"Missing Student export: {export_path}")
    export = _torch_load(export_path)
    require(isinstance(export, Mapping) and set(export) == _EXPORT_KEYS and
            export.get("schema") == EXPORT_SCHEMA,
            "Not a sanitized CRPD Student-only export")
    plans, dataset_json, metadata = export["plans"], export["dataset_json"], export["metadata"]
    validate_plans(plans)
    _validate_probability_resampling(plans)
    _validate_dataset_json(dataset_json)
    require(isinstance(metadata, Mapping) and set(metadata) == _METADATA_KEYS and
            metadata.get("scope") in ("formal", "diagnostic"),
            "Invalid CRPD deployment scope")
    require(metadata["scope"] == "formal" or allow_diagnostic,
            "Diagnostic Student export requires allow_diagnostic=True")
    require(metadata.get("channels") == CHANNELS["student"] and
            metadata.get("configuration") == CONFIGURATION and
            metadata.get("labels") == {"background": 0, "tumor": 1},
            "Student deployment schema changed")
    require(metadata.get("plans_sha256") == PLANS_SHA256 and
            metadata.get("plans_json_sha256") == json_hash(plans) and
            metadata.get("dataset_json_sha256") == json_hash(dataset_json),
            "Embedded deployment plans/dataset binding changed")
    require(metadata.get("inference") == RECIPE["inference"], "Inference operator changed")
    require(method_config({"method": metadata.get("method")}) == metadata["method"], "Deployment method switches changed")
    if metadata["mining_sha256"] is not None:
        _hex_digest(metadata["mining_sha256"], "mining_sha256")
    require(metadata["scope"] != "formal" or metadata["mining_sha256"] is not None,
            "Formal deployment lineage lacks mining digest")
    _student_recipe(metadata.get("training_source_hashes"), metadata.get("data_policy"))
    require(metadata.get("layout_binding") == layout_binding() and
            metadata.get("geometry_contract") == _student_geometry(metadata["training_source_hashes"]) and
            metadata.get("formal_basis") == _FORMAL_BASIS,
            "Student export is not bound to this method's immutable single-rotation policy")
    _hex_digest(metadata.get("source_checkpoint_sha256"), "source_checkpoint_sha256")
    _hex_digest(metadata.get("manifest_sha256"), "manifest_sha256")
    weights = export["network_weights"]
    require(metadata.get("weights_sha256") == _weights_sha(weights), "Student weights digest mismatch")
    require(type(metadata.get("applied_steps")) is int and
            0 <= metadata["applied_steps"] <= metadata.get("step", -1) and
            metadata.get("iteration_counting") ==
            "successful_optimizer_steps; AMP overflow retries same sample",
            "Student deployment optimizer-update accounting changed")
    if metadata["scope"] == "formal":
        require(metadata.get("completed") is True and metadata.get("step") == TOTAL_STEPS and
                metadata.get("epoch") == EPOCHS and metadata.get("applied_steps") == TOTAL_STEPS and
                metadata.get("iteration_counting") ==
                "successful_optimizer_steps; AMP overflow retries same sample" and
                metadata.get("diagnostic_source") is False,
                "Formal Student export has an incomplete or diagnostic source")
    _validate_weights_against_network(weights, plans)
    from .networks import build_network

    target_device = torch.device(device)
    network = build_network(plans=copy.deepcopy(plans), device=target_device,
                            deep_supervision=False, view="student")
    network.load_state_dict(dict(weights), strict=True)
    network.requires_grad_(False).eval()
    return network, copy.deepcopy(plans), copy.deepcopy(dataset_json), copy.deepcopy(metadata)


@torch.no_grad()
def predict_array(network: torch.nn.Module, data, patch_size: Sequence[int], device="cpu",
                  step_size: float = 0.5, mirror_axes: Sequence[int] = (0, 1, 2)) -> torch.Tensor:
    """Return two blended FP32 logits for a strict 2C or 3C network input."""
    require(float(step_size) == 0.5, "CRPD inference tile step is locked to 0.5")
    axes = tuple(mirror_axes)
    require(axes == (0, 1, 2) and all(type(axis) is int for axis in axes),
            "RescueCue requires TTA8 over all three spatial axes")
    mirror_views = tuple(tuple(axis for bit, axis in enumerate(axes) if mask & (1 << bit))
                         for mask in range(1 << len(axes)))
    require(len(patch_size) == 3 and all(type(value) is int and value > 0 for value in patch_size),
            "patch_size must contain three positive integers")
    target_device = torch.device(device)
    image = torch.as_tensor(data)
    from .networks import network_input_channels
    expected_channels = network_input_channels(network)
    require(image.ndim == 4 and image.shape[0] == expected_channels and image.dtype in
            (torch.float16, torch.float32, torch.float64),
            f"Expected floating [{expected_channels},D,H,W] preprocessed input")
    require(bool(torch.isfinite(image).all()), "Prediction input contains NaN/Inf")
    image = image.to(device=target_device, dtype=torch.float32)
    patch = tuple(int(value) for value in patch_size)
    original_shape = tuple(int(value) for value in image.shape[1:])
    padding = []
    pairs = []
    for original, minimum in zip(original_shape, patch):
        difference = max(0, minimum - original)
        pairs.append((difference // 2, difference - difference // 2))
    for lower, upper in reversed(pairs):
        padding.extend((lower, upper))
    padded = F.pad(image, padding, mode="constant", value=0.0) if any(padding) else image

    from nnunetv2.inference.sliding_window_prediction import (
        compute_gaussian,
        compute_steps_for_sliding_window,
    )
    spatial_shape = tuple(int(value) for value in padded.shape[1:])
    steps = compute_steps_for_sliding_window(spatial_shape, patch, 0.5)
    gaussian = compute_gaussian(patch, sigma_scale=1 / 8, value_scaling_factor=10,
                                dtype=torch.float32, device=target_device).float()
    numerator = torch.zeros((2, *spatial_shape), dtype=torch.float32, device=target_device)
    denominator = torch.zeros(spatial_shape, dtype=torch.float32, device=target_device)
    network.eval()
    for start_d in steps[0]:
        for start_h in steps[1]:
            for start_w in steps[2]:
                region = (slice(start_d, start_d + patch[0]),
                          slice(start_h, start_h + patch[1]),
                          slice(start_w, start_w + patch[2]))
                tile = padded[(slice(None), *region)][None]
                tile_logits = torch.zeros((1, 2, *patch), dtype=torch.float32,
                                           device=target_device)
                for mirrored_axes in mirror_views:
                    dimensions = tuple(axis + 2 for axis in mirrored_axes)
                    network_tile = torch.flip(tile, dimensions) if dimensions else tile
                    with torch.autocast(device_type="cuda", dtype=torch.float16,
                                        enabled=target_device.type == "cuda"):
                        result = network(network_tile)
                    logits = result[0] if isinstance(result, (tuple, list)) else result
                    require(torch.is_tensor(logits) and logits.ndim == 5 and
                            tuple(logits.shape) == (1, 2, *patch),
                            "Network output must be [1,2,*patch_size]")
                    logits = logits.float()
                    if dimensions:
                        logits = torch.flip(logits, dimensions)
                    tile_logits.add_(logits)
                tile_logits.div_(len(mirror_views))
                numerator[(slice(None), *region)].add_(tile_logits[0] * gaussian)
                denominator[region].add_(gaussian)
    require(bool((denominator > 0).all()), "Sliding-window traversal did not cover the scan")
    blended = numerator / denominator[None]
    crop = tuple(slice(lower, lower + original) for (lower, _), original in zip(pairs, original_shape))
    blended = blended[(slice(None), *crop)]
    require(tuple(blended.shape) == (2, *original_shape) and bool(torch.isfinite(blended).all()),
            "Invalid FP32 blended logits")
    return blended


def _source_data_plans(geometry=None) -> dict:
    """Select preprocessing from the verified Student metadata."""
    base = Path(__file__).parent / "assets"
    if geometry == _cropped_geometry():
        path = base / "cropped_data_plans.json"
        require(file_sha(path) == _CROPPED_PLANS, "Archived data plans changed")
    else:
        current = geometry_contract()
        require(geometry is None or geometry == current, "Unsupported Student geometry")
        path = base / "dataset498_data_plans.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _native_probability(preprocessed_probability, properties: Mapping,
                        plans: Mapping | None = None, *, reference_shape_zyx=None,
                        reference_spacing_zyx=None) -> np.ndarray:
    """Restore the foreground probability to the original T1W grid."""
    from .case_geometry import inverse_probability_to_native

    source_plans = _source_data_plans() if plans is None else plans
    probability = (preprocessed_probability.detach().cpu().numpy()
                   if torch.is_tensor(preprocessed_probability) else np.asarray(preprocessed_probability))
    return inverse_probability_to_native(probability, properties, source_plans,
                                         reference_shape_zyx, reference_spacing_zyx)


def _read_raw_pair(t1: Path, t2: Path):
    """Read exactly the two deployment channels and reject geometry mismatches early."""
    import SimpleITK as sitk

    reference, other = sitk.ReadImage(str(t1)), sitk.ReadImage(str(t2))
    require(reference.GetDimension() == other.GetDimension() == 3 and
            other.GetSize() == reference.GetSize() and
            np.allclose(other.GetSpacing(), reference.GetSpacing(), rtol=0, atol=1e-6) and
            np.allclose(other.GetOrigin(), reference.GetOrigin(), rtol=0, atol=1e-5) and
            np.allclose(other.GetDirection(), reference.GetDirection(), rtol=0, atol=1e-6),
            "T1/T2 native geometry mismatch")
    pair = np.stack([sitk.GetArrayFromImage(reference), sitk.GetArrayFromImage(other)]).astype(np.float32)
    require(pair.ndim == 4 and np.isfinite(pair).all(), "Raw T1/T2 must be finite 3-D images")
    return pair, reference


def predict(export_path, t1, t2, output_prefix, device="cuda", allow_diagnostic: bool = False):
    """Predict native probability and ``p >= .5`` mask from exactly T1 and T2."""
    export_path, t1, t2 = Path(export_path), Path(t1), Path(t2)
    require(export_path.is_file() and t1.is_file() and t2.is_file(), "Export, T1 and T2 files are required")
    inputs_before = {"export": file_sha(export_path), "t1": file_sha(t1), "t2": file_sha(t2)}
    network, plans, dataset_json, metadata = load_student(export_path, device, allow_diagnostic)
    from .case_geometry import preprocess_pair

    raw_pair, reference = _read_raw_pair(t1, t2)
    raw_spacing = tuple(reversed(reference.GetSpacing()))
    data_plans = _source_data_plans(metadata["geometry_contract"])
    data, properties = preprocess_pair(raw_pair, raw_spacing, data_plans)
    require(data.shape[0] == 2 and np.isfinite(data).all(), "Preprocessor did not produce finite T1,T2 data")
    patch_size = metadata["geometry_contract"]["patch_size"]
    operator = copy.deepcopy(RECIPE["inference"])
    logits = predict_array(network, data, patch_size, device, 0.5, mirror_axes=operator["mirror_axes"])
    # Preserve the approved operator: softmax precedes probability-grid inversion.
    preprocessed_probability = logits.float().softmax(dim=0)[1]
    native_probability = _native_probability(preprocessed_probability, properties, data_plans,
        reference_shape_zyx=raw_pair.shape[1:], reference_spacing_zyx=raw_spacing)
    native_mask = (native_probability.astype(np.float64) >= 0.5).astype(np.uint8)
    inputs_after = {"export": file_sha(export_path), "t1": file_sha(t1), "t2": file_sha(t2)}
    require(inputs_before == inputs_after, "Prediction inputs changed while inference was running")

    prefix = Path(output_prefix)
    probability_path = Path(str(prefix) + "_probability.nii.gz")
    mask_path = Path(str(prefix) + "_mask.nii.gz")
    report_path = Path(str(prefix) + "_report.json")
    for path in (probability_path, mask_path, report_path):
        require(not path.exists(), f"Refusing to overwrite prediction output: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    import SimpleITK as sitk

    require(tuple(reversed(reference.GetSize())) == native_probability.shape,
            "Restored probability shape does not match native T1 geometry")

    def write_image(array: np.ndarray, path: Path) -> None:
        image = sitk.GetImageFromArray(array)
        image.CopyInformation(reference)
        temporary = path.with_name(path.name + ".partial.nii.gz")
        sitk.WriteImage(image, str(temporary), True)
        os.replace(temporary, path)

    write_image(native_probability.astype(np.float32, copy=False), probability_path)
    write_image(native_mask, mask_path)
    report = {
        "schema": "crpd-native-prediction-v6-geometryA",
        "geometry_contract": metadata["geometry_contract"],
        "case_geometry": properties,
        "native_spacing_zyx": list(raw_spacing),
        "native_origin_xyz": list(reference.GetOrigin()),
        "native_direction": list(reference.GetDirection()),
        "scope": metadata["scope"],
        "channels": list(CHANNELS["student"]),
        "inputs": inputs_before,
        "outputs": {"probability": str(probability_path), "mask": str(mask_path)},
        "output_sha256": {"probability": file_sha(probability_path), "mask": file_sha(mask_path)},
        "native_shape_zyx": list(native_probability.shape),
        "inference": operator,
        "operator_order": ["mirror, predict, undo flips and average eight tile logits",
                           "FP32 Gaussian logit blending", "two-class softmax",
                           "order-1/order-z-0 probability resampling", "p>=0.5"],
        "source_checkpoint_sha256": metadata["source_checkpoint_sha256"],
        "manifest_sha256": metadata["manifest_sha256"],
    }
    atomic_json(report_path, report)
    return report


def main(argv=None):
    """Run inference on one co-registered precontrast pair."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--export", required=True, help="Fixed-final Student export")
    parser.add_argument("--t1", required=True)
    parser.add_argument("--t2", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    report = predict(args.export, args.t1, args.t2, args.output_prefix, args.device)
    print(json.dumps(report["outputs"], indent=2))


if __name__ == "__main__":
    main()
