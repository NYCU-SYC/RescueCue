"""Full-field preprocessing and restoration of predictions to native T1W space."""
from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import numpy as np

from .preprocessing.full_fov_geometry import FULL_FOV_POLICY, fixed512_geometry
from .preprocessing.default_preprocessor import CROPPED_POLICY, CROPPED_SPACING
from .preprocessing.default_preprocessor import DefaultPreprocessor, cropped_geometry, resample
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

CONFIGURATION = "3d_fullres"
PAIR_DATASET_JSON = {"channel_names": {"0": "T1", "1": "T2"},
                     "labels": {"background": 0, "tumor": 1},
                     "file_ending": ".nii.gz"}


def _configuration(source_plans: Mapping):
    if not isinstance(source_plans, Mapping):
        raise ValueError("Dataset498 data plans must be a mapping")
    cfg = source_plans.get("configurations", {}).get(CONFIGURATION)
    if not isinstance(cfg, Mapping):
        raise ValueError("Missing 3D data configuration")
    policy = cfg.get("spatial_preprocessing")
    if policy == CROPPED_POLICY:
        if cfg.get("spacing_is_case_specific") is not False or cfg.get("spacing") != list(CROPPED_SPACING):
            raise ValueError("Incorrect fixed spacing")
    elif policy != FULL_FOV_POLICY or cfg.get("spacing_is_case_specific") is not True:
        raise ValueError("Unsupported data geometry")
    if source_plans.get("transpose_forward") is None or source_plans.get("transpose_backward") is None:
        raise ValueError("Dataset498 data plans require transpose axes")
    if list(cfg.get("use_mask_for_norm", [])) != [False, False, False] or \
            list(cfg.get("normalization_schemes", [])) != ["ZScoreNormalization"] * 3:
        raise ValueError("Dataset498 pair normalization is not independently unmasked ZScore")
    return cfg


def _array_shape(value, name):
    try:
        original = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} is invalid") from exc
    if original.shape != (3,) or not np.isfinite(original).all() or \
            np.any(original <= 0) or np.any(original != np.rint(original)) or \
            np.any(original > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must be a positive 3D shape")
    return original.astype(np.int64)


def _spacing(value, name):
    try:
        spacing = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} is invalid") from exc
    if spacing.shape != (3,) or np.any(spacing <= 0) or not np.isfinite(spacing).all():
        raise ValueError(f"{name} must be three positive finite values")
    return spacing


def _axes(source_plans):
    forward = tuple(source_plans["transpose_forward"])
    backward = tuple(source_plans["transpose_backward"])
    if sorted(forward) != [0, 1, 2] or sorted(backward) != [0, 1, 2] or \
            tuple(forward[i] for i in backward) != (0, 1, 2):
        raise ValueError("Dataset498 transpose axes are not inverse permutations")
    return forward, backward


def validate_case_geometry(properties: Mapping, source_plans: Mapping,
                           raw_shape_zyx: Sequence[int] | None = None,
                           raw_spacing_zyx: Sequence[float] | None = None) -> dict:
    """Validate crop bounds and the corresponding sampling grid.

    `properties` may be a producer PKL or the `nnunet` geometry portion of a
    prepared manifest. The returned dict is JSON-safe and suitable for native
    inverse mapping; it does not certify raw provenance by itself.
    """
    policy = _configuration(source_plans)["spatial_preprocessing"]
    forward, backward = _axes(source_plans)
    if not isinstance(properties, Mapping):
        raise ValueError("case geometry properties must be a mapping")
    source_shape = _array_shape(properties.get("shape_before_cropping"), "shape_before_cropping")
    before_resampling = _array_shape(properties.get("shape_after_cropping_and_before_resampling"),
                                     "shape_after_cropping_and_before_resampling")
    prepared_shape = _array_shape(properties.get("shape_after_resampling"), "shape_after_resampling")
    spacing_native = _spacing(properties.get("spacing"), "native spacing")
    target_spacing = _spacing(properties.get("spacing_after_resampling"), "effective spacing")
    bbox = properties.get("bbox_used_for_cropping")
    if not isinstance(bbox, list) or len(bbox) != 3:
        raise ValueError("Missing crop bounds")
    for interval, size, cropped in zip(bbox, source_shape, before_resampling):
        if (not isinstance(interval, list) or len(interval) != 2 or
                any(type(n) is not int for n in interval) or
                not 0 <= interval[0] < interval[1] <= size or interval[1] - interval[0] != cropped):
            raise ValueError("Invalid crop bounds")
    if policy == FULL_FOV_POLICY:
        if not np.array_equal(before_resampling, source_shape):
            raise ValueError("Expected the entire field of view")
        expected_shape, expected_spacing = fixed512_geometry(source_shape, spacing_native[list(forward)])
    else:
        expected_shape, expected_spacing = cropped_geometry(before_resampling, spacing_native[list(forward)])
    if not np.array_equal(prepared_shape, expected_shape) or \
            not np.allclose(target_spacing, expected_spacing, rtol=1e-7, atol=1e-8):
        raise ValueError("Dataset498 case shape/effective spacing is inconsistent")
    if properties.get("spatial_preprocessing") != policy:
        raise ValueError("Dataset498 case geometry policy differs")
    if raw_shape_zyx is not None:
        shape_raw = _array_shape(raw_shape_zyx, "raw_shape_zyx")
        if not np.array_equal(source_shape, shape_raw[list(forward)]):
            raise ValueError("Dataset498 case geometry differs from raw image shape")
    if raw_spacing_zyx is not None:
        spacing_raw = _spacing(raw_spacing_zyx, "raw_spacing_zyx")
        if not np.allclose(spacing_native, spacing_raw, rtol=1e-7, atol=1e-8):
            raise ValueError("Dataset498 case geometry differs from raw image spacing")
    result = {
        "spatial_preprocessing": policy,
        "spacing": spacing_native.tolist(),
        "shape_before_cropping": source_shape.tolist(),
        "bbox_used_for_cropping": bbox,
        "shape_after_cropping_and_before_resampling": before_resampling.tolist(),
        "spacing_after_resampling": target_spacing.tolist(),
        "shape_after_resampling": prepared_shape.tolist(),
        "transpose_forward": list(forward), "transpose_backward": list(backward),
    }
    if "sitk_stuff" in properties:
        result["sitk_stuff"] = copy.deepcopy(properties["sitk_stuff"])
    return result


def preprocess_pair(raw_pair_czyx: np.ndarray, raw_properties: Mapping | Sequence[float],
                    source_plans: Mapping, *, seg_native: np.ndarray | None = None,
                    dataset_json: Mapping | None = None) -> tuple[np.ndarray, dict]:
    """Apply the bound preprocessing plan to the T1W/T2W pair."""
    processed, _, geometry = preprocess_pair_and_seg(
        raw_pair_czyx, raw_properties, source_plans,
        seg_native=seg_native, dataset_json=dataset_json)
    return processed, geometry


def preprocess_pair_and_seg(raw_pair_czyx: np.ndarray,
                            raw_properties: Mapping | Sequence[float],
                            source_plans: Mapping, *, seg_native: np.ndarray | None = None,
                            dataset_json: Mapping | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """The same pair-only replay, additionally returning its GT/validity mask.

    In particular, a caller must not use Full3's pseudo/nonzero segmentation
    to decide any Student validity, mining, or crop metadata.
    """
    _configuration(source_plans)
    forward, _ = _axes(source_plans)
    image = np.asarray(raw_pair_czyx)
    if image.ndim != 4 or image.shape[0] != 2 or not np.isfinite(image).all():
        raise ValueError("Student raw pair must be finite [T1,T2,D,H,W]")
    props = (copy.deepcopy(dict(raw_properties)) if isinstance(raw_properties, Mapping)
             else {"spacing": list(raw_properties)})
    raw_spacing = _spacing(props.get("spacing"), "raw pair spacing")
    seg = None
    if seg_native is not None:
        seg = np.asarray(seg_native)
        if seg.shape != (1, *image.shape[1:]):
            raise ValueError("Student GT must match raw pair shape")
    manager = PlansManager(copy.deepcopy(dict(source_plans)))
    configuration = manager.get_configuration(CONFIGURATION)
    processed, processed_seg = DefaultPreprocessor(verbose=False).run_case_npy(
        image, seg, props, manager, configuration,
        dict(dataset_json or PAIR_DATASET_JSON))
    geometry = validate_case_geometry(props, source_plans, image.shape[1:], raw_spacing)
    if processed.shape != (2, *geometry["shape_after_resampling"]):
        raise ValueError("Student producer output shape differs from case geometry")
    return np.asarray(processed, dtype=np.float32), np.asarray(processed_seg), geometry


def inverse_probability_to_native(prob_dhw: np.ndarray, geometry: Mapping,
                                  source_plans: Mapping,
                                  reference_shape_zyx: Sequence[int],
                                  reference_spacing_zyx: Sequence[float]) -> np.ndarray:
    """Resample directly to the original grid for full-field Students."""
    case = validate_case_geometry(geometry, source_plans,
                                  reference_shape_zyx, reference_spacing_zyx)
    probability = np.asarray(prob_dhw, dtype=np.float32)
    expected = tuple(case["shape_after_resampling"])
    if probability.shape != expected or not np.isfinite(probability).all():
        raise ValueError("prepared probability shape/values differ from case geometry")
    manager = PlansManager(copy.deepcopy(dict(source_plans)))
    cfg = manager.get_configuration(CONFIGURATION)
    restored = resample(cfg, "probabilities",
        probability[None], case["shape_after_cropping_and_before_resampling"],
        case["spacing_after_resampling"],
        np.asarray(case["spacing"])[case["transpose_forward"]].tolist())
    if case["spatial_preprocessing"] == FULL_FOV_POLICY:
        native = np.asarray(restored[0], dtype=np.float32)
    else:
        native = np.zeros(case["shape_before_cropping"], dtype=np.float32)
        region = tuple(slice(lo, hi) for lo, hi in case["bbox_used_for_cropping"])
        native[region] = np.clip(restored[0], 0.0, 1.0)
    native = native.transpose(case["transpose_backward"])
    if native.shape != tuple(reference_shape_zyx) or not np.isfinite(native).all():
        raise ValueError("inverse probability does not match native T1 grid")
    return native


__all__ = ["CONFIGURATION", "validate_case_geometry", "preprocess_pair",
           "preprocess_pair_and_seg",
           "inverse_probability_to_native"]
