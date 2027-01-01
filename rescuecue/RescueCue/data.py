"""Hash-bound CRPD preparation and deterministic nnU-Net batch replay."""
from __future__ import annotations

import copy
import hashlib
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from . import contract, lossless_arrays

SCHEMA = "crpd-rescuecue-dataset498-combined3-prepared-v6-geometryA"
SOURCE_SCHEMA = "crpd-rescuecue-dataset498-combined3-source-v6-geometryA"
STREAM_SCHEMA = "crpd-rescuecue-dataset498-combined3-indexed-stream-v6-geometryA"
_CFG = "3d_fullres"
_UINT32 = 2**32 - 1
_DATASET_JSON = {"channel_names": {"0": "T1", "1": "T2"},
                 "labels": {"background": 0, "tumor": 1}, "file_ending": ".nii.gz"}
_WORKER_CONTEXT = None
_TRANSFORM_CACHE = {}


class _Combined3LogicalView:
    """Expose Dataset498 physical [T1,T2,T1c] as Legacy logical [T1,T2,T1c].

    The only voxel materialization occurs after spatial slicing. Student
    `data[:2]` therefore never touches physical channel 2 / T1c.
    """

    def __init__(self, mapped: np.ndarray, channels=(0, 1, 2)):
        self.mapped = mapped
        self.channels = tuple(channels)
        self.ndim = 4
        self.shape = (len(self.channels), *mapped.shape[1:])
        self.dtype = mapped.dtype

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _Combined3LogicalView(self.mapped, self.channels[index])
        if not isinstance(index, tuple) or len(index) != 4:
            raise IndexError("Combined3 view requires channel and three spatial slices")
        channel, *spatial = index
        selected = self.channels[channel] if isinstance(channel, slice) else (self.channels[channel],)
        # Each channel read is bounded by the already chosen spatial crop.
        result = np.stack([self.mapped[(source, *spatial)] for source in selected])
        return result if isinstance(channel, slice) else result[0]


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (tuple, list)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hash_json(value: Any) -> str:
    return contract.json_hash(_canonical(value))


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.blake2b(digest_size=8, person=b"CRPDdata")
    for part in parts:
        encoded = str(part).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    return int.from_bytes(digest.digest(), "little") % _UINT32


def _source_path(value: Any, base: Path, name: str) -> Path:
    if isinstance(value, Mapping):
        value = value.get("path")
    contract.require(isinstance(value, (str, os.PathLike)) and bool(str(value)),
                     f"{name} requires an explicit path")
    candidate = Path(value)
    candidate = (base / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    contract.require(candidate.is_file(), f"Missing {name}: {candidate}")
    return candidate


def _nifti_path(value: Any, base: Path, name: str) -> Path:
    path = _source_path(value, base, name)
    contract.require(path.name.lower().endswith((".nii", ".nii.gz")),
                     f"Raw {name} must be NIfTI so actual geometry can be verified")
    return path


def _safe_token(value: Any, name: str) -> str:
    contract.require(isinstance(value, str)
                     and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value))
                     and value not in (".", ".."),
                     f"{name} must use only ASCII letters, digits, dot, underscore, or hyphen")
    return value


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": contract.file_sha(path),
            "bytes": int(path.stat().st_size)}


def _fingerprint(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
            "ctime_ns": int(stat.st_ctime_ns), "dev": int(stat.st_dev),
            "ino": int(stat.st_ino)}


def _load_array_artifact(entry: Mapping[str, Any], name: str) -> np.ndarray:
    if entry.get("format") == lossless_arrays.FORMAT:
        return lossless_arrays.load(entry)
    contract.require(isinstance(entry, Mapping) and {"path", "sha256", "bytes"} <= set(entry),
                     f"Prepared {name} lacks path/hash/size binding")
    path = Path(str(entry["path"])).resolve()
    contract.require(path.is_file(), f"Prepared {name} is missing: {path}")
    contract.require(path.stat().st_size == int(entry["bytes"]), f"Prepared {name} size changed")
    contract.require(contract.file_sha(path) == str(entry["sha256"]), f"Prepared {name} hash changed")
    return np.asarray(np.load(path, mmap_mode="r", allow_pickle=False))


def _geometry(image: Any) -> dict[str, Any]:
    size = np.asarray(image.GetSize(), dtype=np.int64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    contract.require(np.all(size > 0) and np.all(np.isfinite(spacing)) and np.all(spacing > 0),
                     "Invalid NIfTI size/spacing")
    contract.require(np.all(np.isfinite(origin)) and np.all(np.isfinite(direction))
                     and np.allclose(direction.T @ direction, np.eye(3), rtol=0, atol=1e-6),
                     "Invalid NIfTI affine")
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin
    return {"coordinate_system": "SimpleITK_LPS", "size_xyz": size.tolist(),
            "spacing_xyz": spacing.tolist(), "origin_xyz": origin.tolist(),
            "direction": direction.reshape(-1).tolist(), "affine_lps": affine.tolist()}


def _assert_same_geometry(reference: Mapping[str, Any], other: Mapping[str, Any], name: str) -> None:
    size = np.asarray(reference["size_xyz"], dtype=np.int64)
    contract.require(np.array_equal(size, other["size_xyz"]), f"Actual NIfTI size mismatch for {name}")
    corners = np.asarray(np.meshgrid(*[(-.5, float(n) - .5) for n in size], indexing="ij")).reshape(3, -1).T
    points = np.c_[corners, np.ones(len(corners))]
    a, b = np.asarray(reference["affine_lps"]), np.asarray(other["affine_lps"])
    displacement = np.linalg.norm((points @ a.T)[:, :3] - (points @ b.T)[:, :3], axis=1)
    tolerance = min(1e-4, .001 * min(reference["spacing_xyz"]), .001 * min(other["spacing_xyz"]))
    contract.require(float(displacement.max(initial=0.0)) <= tolerance,
                     f"Actual NIfTI affine mismatch for {name}")


def _left_right_axis(geometry: Mapping[str, Any], transpose: Sequence[int]) -> int:
    direction = np.asarray(geometry["direction"], dtype=np.float64).reshape(3, 3)
    # Section 26 prescribes an array-axis stress flip. For oblique MRI use
    # the voxel axis with greatest L/R direction cosine, without reorientation
    # or a new interpolation. It is not a physical-plane registration.
    voxel_axis = int(np.argmax(np.abs(direction[0])))
    return list(map(int, transpose)).index(2 - voxel_axis)  # SITK array is z,y,x


def _preprocessing_signature(plans: Mapping[str, Any]) -> dict[str, Any]:
    cfg = plans["configurations"][_CFG]
    return _canonical({"preprocessor": "DefaultPreprocessor", "configuration": _CFG,
        "transpose_forward": plans["transpose_forward"],
        "spatial_preprocessing": cfg["spatial_preprocessing"],
        "spacing_is_case_specific": cfg["spacing_is_case_specific"],
        "spacing_reference_only": cfg["spacing"],
        "normalization_schemes": cfg["normalization_schemes"],
        "use_mask_for_norm": cfg["use_mask_for_norm"],
        "resampling_fn_data": cfg["resampling_fn_data"],
        "resampling_fn_data_kwargs": cfg["resampling_fn_data_kwargs"],
        "resampling_fn_seg": cfg["resampling_fn_seg"],
        "resampling_fn_seg_kwargs": cfg["resampling_fn_seg_kwargs"]})


def _dependency_sources() -> dict[str, Any]:
    """Bind the package-local audited geometry/augmentation implementation."""
    package = Path(__file__).resolve().parent
    files = [package / "geometry.py", package / "case_geometry.py",
             package / "preprocessing/default_preprocessor.py",
             package / "preprocessing/full_fov_geometry.py",
             package / "preprocessing/resampling.py"]
    return {path.name: _artifact(path) for path in files}


def _native_components(gt: np.ndarray) -> np.ndarray:
    from scipy.ndimage import label
    labels, count = label(gt > 0, structure=np.ones((3, 3, 3), dtype=np.uint8))
    contract.require(count <= np.iinfo(np.uint32).max, "Native component count exceeds uint32")
    return labels.astype(np.uint32, copy=False)


def _raw_inputs(case: Mapping[str, Any], base: Path) -> tuple[dict[str, Path], dict[str, Any]]:
    modalities = case.get("modalities")
    contract.require(isinstance(modalities, Mapping), "Each case requires modalities t1/t2/t1c")
    gt_entry = case.get("gt", case.get("native_gt"))
    contract.require(gt_entry is not None, "Each case requires native GT")
    paths = {name: _nifti_path(modalities.get(name), base, name) for name in ("t1", "t2", "t1c")}
    paths["gt"] = _nifti_path(gt_entry, base, "gt")
    return paths, {name: _artifact(path) for name, path in paths.items()}


def _preprocess_raw(case: Mapping[str, Any], base: Path,
                    data_plans: Mapping[str, Any]) -> tuple:
    import SimpleITK as sitk
    from nnunetv2.preprocessing.cropping.cropping import create_nonzero_mask
    from .preprocessing.default_preprocessor import DefaultPreprocessor
    from .geometry import preprocessing_cue_coverage, resample_side_maps_nearest
    from .case_geometry import preprocess_pair_and_seg, validate_case_geometry
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    paths, bindings = _raw_inputs(case, base)
    images = {name: sitk.ReadImage(str(path)) for name, path in paths.items()}
    geometries = {name: _geometry(image) for name, image in images.items()}
    for name in ("t2", "t1c", "gt"):
        _assert_same_geometry(geometries["t1"], geometries[name], name)
    arrays = {name: np.asarray(sitk.GetArrayFromImage(image)) for name, image in images.items()}
    contract.require(all(array.ndim == 3 for array in arrays.values()), "Raw NIfTI inputs must be 3D")
    contract.require(all(np.all(np.isfinite(arrays[n])) for n in ("t1", "t2", "t1c")),
                     "Raw modalities contain nonfinite voxels")
    gt_float = arrays["gt"]
    contract.require(np.all(np.isfinite(gt_float)) and np.array_equal(gt_float, np.rint(gt_float))
                     and np.all(gt_float >= 0), "Native GT must be finite nonnegative integer")
    rounded_gt = np.rint(gt_float)
    contract.require(float(rounded_gt.max(initial=0)) <= float(np.iinfo(np.int64).max),
                     "Native GT label exceeds int64")
    gt_native = rounded_gt.astype(np.int64)
    original_labels = sorted(map(int, np.unique(gt_native[gt_native > 0]).tolist()))
    ids_native = _native_components(gt_native)

    manager = PlansManager(copy.deepcopy(dict(data_plans)))
    cfg = manager.get_configuration(_CFG)
    rw = manager.image_reader_writer_class()
    student_raw, student_props = rw.read_images([str(paths["t1"]), str(paths["t2"])])
    full_raw, full_props = rw.read_images(
        [str(paths["t1"]), str(paths["t2"]), str(paths["t1c"])])
    gt_read, _ = rw.read_seg(str(paths["gt"]))
    contract.require(np.array_equal(np.rint(gt_read[0]).astype(np.int64), gt_native),
                     "Reader changed native GT order/values")
    gt_union_read = (gt_read > 0).astype(gt_read.dtype, copy=False)
    student, student_seg, student_meta = preprocess_pair_and_seg(
        student_raw, student_props, data_plans, seg_native=gt_union_read)
    # The genuine full-FOV producer normalizes each channel independently.
    # Replaying Full3 on the same GT and spatial grid proves the shared pair
    # is bitwise identical; Full3 is never used to choose Student geometry.
    full, full_seg = DefaultPreprocessor(verbose=False).run_case_npy(
        full_raw, gt_union_read, full_props, manager, cfg,
        {"channel_names": {"0": "T1", "1": "T2", "2": "T1c"},
         "labels": {"background": 0, "tumor": 1}, "file_ending": ".nii.gz"})
    full_geometry = validate_case_geometry(full_props, data_plans,
                                           full_raw.shape[1:], full_props["spacing"])
    contract.require(full.shape == (3, *student.shape[1:])
                     and np.array_equal(student, full[:2])
                     and np.array_equal(student_seg, full_seg)
                     and _canonical(student_meta) == _canonical(full_geometry),
                     "Student T1/T2 or geometry differs from Dataset498 Full3 raw replay")

    transpose = tuple(map(int, manager.transpose_forward))
    ids_t = ids_native.transpose(transpose)
    student_native = np.stack([arrays["t1"], arrays["t2"]]).astype(np.float32)
    valid_native = create_nonzero_mask(student_native)
    valid_native &= np.isfinite(student_native).all(0)
    valid_t = valid_native.transpose(transpose)
    slices = tuple(slice(int(lo), int(hi)) for lo, hi in student_meta["bbox_used_for_cropping"])
    original_spacing = [float(student_props["spacing"][i]) for i in transpose]
    target_spacing = list(map(float, student_meta["spacing_after_resampling"]))
    ids, valid = resample_side_maps_nearest(ids_t[slices], valid_t[slices], student.shape[1:],
        original_spacing, target_spacing,
        force_separate_z=cfg.configuration["resampling_fn_seg_kwargs"].get("force_separate_z"))
    data_resampling = cfg.configuration["resampling_fn_data_kwargs"]
    cue_coverage = preprocessing_cue_coverage(
        ids_t[slices].shape, student.shape[1:], original_spacing, target_spacing,
        order=int(data_resampling.get("order", 3)), order_z=int(data_resampling.get("order_z", 0)),
        force_separate_z=data_resampling.get("force_separate_z"))
    semantic = (student_seg[0] > 0).astype(np.uint8)
    valid &= student_seg[0] >= 0
    # Nearest validity is passive metadata. It must never remove a positive
    # voxel produced by the authoritative archived semantic interpolation.
    valid |= semantic > 0
    before = ids.copy()
    ids[~((semantic > 0) & valid)] = 0
    data = np.stack([student[0], student[1], full[2]]).astype(np.float32, copy=False)
    contract.require(np.all(np.isfinite(data)), "Preprocessing produced nonfinite data")
    label_to_native = {str(label): sorted(map(int, np.unique(ids_native[gt_native == label]).tolist()))
                       for label in original_labels}
    native_to_labels = {str(native_id): sorted(label for label in original_labels
                                               if native_id in label_to_native[str(label)])
                        for native_id in range(1, int(ids_native.max(initial=0)) + 1)}
    properties = {"preprocessing": _preprocessing_signature(data_plans), "nnunet": student_meta,
        "raw_geometry": geometries, "preprocessed_shape": list(map(int, semantic.shape)),
        "left_right_array_axis": _left_right_axis(geometries["t1"], transpose),
        "diagnostic_flip_definition": "array_axis_with_largest_absolute_LR_direction_cosine_no_resampling",
        "native_shape_zyx": list(map(int, gt_native.shape)),
        "native_component_count": int(ids_native.max(initial=0)),
        "native_positive_voxel_count": int(np.count_nonzero(gt_native > 0)),
        "original_gt_labels": original_labels,
        "original_gt_label_to_native_ids": label_to_native,
        "native_id_to_original_gt_labels": native_to_labels,
        "original_gt_source_sha256": bindings["gt"]["sha256"],
        "semantic_gt_definition": "finite_nonnegative_native_gt_greater_than_zero_union",
        "cue_coverage_definition": "T1_T2_source_FOV_complete_preprocessing_interpolation_stencil",
        "ids_removed_outside_semantic": int(np.count_nonzero(before != ids)),
        "full_teacher_preprocessing": _preprocessing_signature(data_plans),
        "paired_grid_anchor": "T1_T2_full_FOV_fixed512_shared_by_Full3C_Shared2C_and_Student2C",
        "paired_tensor_channels": ["T1", "T2", "T1c"],
        "full_view_indices": [0, 2, 1], "shared_student_view_indices": [0, 1]}
    return data, semantic, ids, valid.astype(bool), cue_coverage, properties, bindings


def _require_bound_entry(value: Any, base: Path, name: str) -> tuple[Path, dict[str, Any]]:
    contract.require(isinstance(value, Mapping) and isinstance(value.get("sha256"), str),
                     f"Verified reuse requires a declared SHA256 for {name}")
    path = _source_path(value, base, name)
    actual = _artifact(path)
    contract.require(value["sha256"] == actual["sha256"], f"Declared {name} SHA256 differs")
    if "bytes" in value:
        contract.require(int(value["bytes"]) == actual["bytes"], f"Declared {name} size differs")
    return path, actual


def _assert_replay_match(cached_data: np.ndarray, cached_y: np.ndarray,
                         cached_geometry: Mapping[str, Any], replay: tuple) -> None:
    replay_data, replay_y, replay_ids, replay_valid, _, replay_properties, _ = replay
    contract.require(cached_data.shape == replay_data.shape
                     and np.allclose(cached_data, replay_data, rtol=1e-5, atol=1e-6, equal_nan=False),
                     "Preprocessed cache data does not replay from raw inputs")
    contract.require(np.array_equal(cached_y, replay_y),
                     "Preprocessed cache semantic GT does not replay from raw inputs")
    contract.require(_canonical(cached_geometry) == _canonical(replay_properties["nnunet"]),
                     "Dataset498 producer PKL geometry does not replay from raw inputs")
    contract.require(replay_ids.shape == replay_y.shape == replay_valid.shape,
                     "Raw-derived sidecars differ from the verified cache grid")


def _reuse_preprocessed(case: Mapping[str, Any], base: Path,
                        data_plans: Mapping[str, Any]) -> tuple:
    pre = case.get("preprocessed")
    contract.require(isinstance(pre, Mapping) and pre.get("format") == "nnunet-full3c-v1"
                     and pre.get("data_plans_sha256") == contract.DATA_PLANS_SHA256,
                     "Preprocessed reuse lacks exact Dataset498 data-plan binding")
    expected_signature = _preprocessing_signature(data_plans)
    contract.require(_canonical(pre.get("preprocessing")) == expected_signature,
                     "Preprocessed reuse metadata differs from archived pipeline")
    _, raw_actual = _raw_inputs(case, base)
    declared = pre.get("source_sha256")
    contract.require(isinstance(declared, Mapping) and set(declared) == set(raw_actual),
                     "Preprocessed reuse source hashes are incomplete")
    for name, binding in raw_actual.items():
        contract.require(declared[name] == binding["sha256"], f"Reused source changed: {name}")
    # Declared hashes and plan names are provenance only. Actual cache
    # admission always requires a fresh raw replay.
    replay = _preprocess_raw(case, base, data_plans)

    if pre.get("format") == "nnunet-full3c-v1":
        paths = {}
        for name in ("full_data", "full_seg", "full_plans", "full_properties"):
            paths[name], _ = _require_bound_entry(pre.get(name), base, f"preprocessed.{name}")
        cached_full_plans = contract.read_json(paths["full_plans"])
        contract.require(contract.file_sha(paths["full_plans"]) == contract.DATA_PLANS_SHA256
                         and _preprocessing_signature(cached_full_plans) == expected_signature,
                         "Dataset498 cache plans differ from approved full-FOV data plans")
        full = np.asarray(np.load(paths["full_data"], mmap_mode="r", allow_pickle=False))
        full_seg = np.asarray(np.load(paths["full_seg"], mmap_mode="r", allow_pickle=False))
        contract.require(full.ndim == 4 and full.shape[0] == 3
                         and full_seg.ndim == 4 and full_seg.shape == (1, *full.shape[1:]),
                         "Dataset498 cache must be physical [T1,T2,T1c] and one-channel segmentation")
        # Dataset498's physical cache is already the Legacy logical order.
        # Full Teacher reordering happens only at the network view boundary.
        cached_data = np.asarray(full[[0, 1, 2]], dtype=np.float32)
        cached_y = (full_seg[0] > 0).astype(np.uint8)
        replay_data, replay_y, replay_ids, replay_valid, replay_coverage, replay_properties, _ = replay
        import pickle
        from .case_geometry import validate_case_geometry
        with paths["full_properties"].open("rb") as handle:
            cached_properties = pickle.load(handle)
        cached_geometry = validate_case_geometry(cached_properties, data_plans,
            replay_properties["native_shape_zyx"], replay_properties["nnunet"]["spacing"])
        _assert_replay_match(cached_data, cached_y, cached_geometry, replay)
        replay_properties["source_cache_properties"] = _artifact(paths["full_properties"])
        return (cached_data, cached_y, replay_ids, replay_valid,
                replay_coverage, replay_properties, raw_actual)

    contract.require(False, "Only the bound Dataset498 full3c source cache is admissible")


def _save_array(path: Path, value: np.ndarray) -> dict[str, Any]:
    if np.asarray(value).dtype.kind in ("b", "u"):
        return lossless_arrays.save(path, value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(value), allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    result = _artifact(path)
    result.update({"shape": list(map(int, value.shape)), "dtype": str(value.dtype)})
    return result


def _telemetry(y: np.ndarray, ids: np.ndarray, valid: np.ndarray, native_count: int,
               removed_outside: int) -> dict[str, Any]:
    foreground = (y > 0) & valid
    represented = set(map(int, np.unique(ids[foreground & (ids > 0)]).tolist()))
    return {"foreground_voxels": int(np.count_nonzero(foreground)),
        "orphan_foreground_voxels": int(np.count_nonzero(foreground & (ids == 0))),
        "ids_outside_foreground": int(np.count_nonzero((ids > 0) & ~foreground)),
        "ids_removed_outside_semantic": int(removed_outside),
        "native_component_count": int(native_count), "represented_component_count": len(represented),
        "fully_lost_native_ids": sorted(set(range(1, int(native_count) + 1)) - represented)}


def _teacher_exposure(roles, local=False):
    origin = "user_declared_train_roster" if local else "new_dataset498_v6_geometryA_same_frozen_fold0_by_view"
    return {k: {"teacher_pretraining": origin,
                "teacher_training_roster_requires_ready_receipt": not local,
                "teacher_initialization_matched": False,
                "mining_fit_cases": r["mining_fit"],
                "projector_fit_cases": r["projector_fit"],
                "student_fit_cases": r["student_fit"],
                "normalization": "per_case_no_cohort_fit"} for k, r in roles.items()}


def _split_inventory(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result = {}
    for split in ("U", "V", "T"):
        tokens = sorted(str(case["case_token"]) for case in cases if case.get("split") == split)
        result[split] = {"case_count": len(tokens), "case_roster_sha256": _hash_json(tokens)}
    return result


def _confirmation_eligible(cases: Sequence[Mapping[str, Any]], identity_scope: str,
                           diagnostic: bool) -> bool:
    return bool(identity_scope == "verified_patient" and not diagnostic
                and any(case.get("split") == "T" for case in cases))


def _full_teacher_preprocessing(config: Mapping[str, Any]):
    root = Path(str(config.get("full_teacher_source", ""))).resolve()
    contract.require(bool(config.get("full_teacher_source")) and root.is_dir(),
                     "prepare requires full_teacher_source pointing to the immutable Dataset498 3C bundle")
    plans_path, dataset_path = root / "nnUNetPlans.json", root / "dataset.json"
    contract.require(plans_path.is_file() and dataset_path.is_file(),
                     "Dataset498 nnUNetPlans.json/dataset.json are missing")
    plans, dataset = contract.read_json(plans_path), contract.read_json(dataset_path)
    contract.validate_data_geometry_root(root)
    from .modality_layout import PHYSICAL_CHANNEL_NAMES
    contract.require(dataset.get("channel_names") == PHYSICAL_CHANNEL_NAMES
                     and dataset.get("labels") == {"background": 0, "tumor": 1},
                     "Dataset498 source must be physically ordered T1/T2/T1c with binary labels")
    return plans, {"plans": _artifact(plans_path), "dataset": _artifact(dataset_path),
                   "dataset_json": _canonical(dataset),
                   "role": "dataset498_prepared_data_geometry_only_not_teacher_network",
                   "model_plans_sha256": contract.PLANS_SHA256,
                   "prepared_data_plans_sha256": contract.DATA_PLANS_SHA256,
                   "preprocessing": _preprocessing_signature(plans)}


def _study_inputs(config):
    """Build an independent prepared tree from an explicit source manifest."""
    contract.require(isinstance(config, Mapping), "config must be a mapping")
    contract.require(bool(config.get("source_manifest")), "source_manifest is required")
    contract.require(bool(config.get("output_root")), "output_root is required")
    from .student_preprocessing_gate import validate_student_preprocessing_qc
    dataset_root = Path(str(config.get("dataset498_root", ""))).resolve()
    contract.require(bool(config.get("dataset498_root")) and dataset_root.is_dir(),
                     "A new immutable Dataset498 3C dataset498_root is required")
    qc_binding = validate_student_preprocessing_qc(dataset_root)
    contract.require(Path(str(config.get("full_teacher_source", ""))).resolve() == dataset_root,
                     "Full Teacher source and Student release must be the same Dataset498 root")
    dataset_meta = contract.read_json(dataset_root / "dataset.json")
    from .modality_layout import PHYSICAL_CHANNEL_NAMES, layout_binding
    contract.require(dataset_meta.get("channel_names") == PHYSICAL_CHANNEL_NAMES,
                     "Dataset498 release must declare physical T1/T2/T1c in order")
    source_path = Path(str(config["source_manifest"])).resolve()
    contract.require(source_path.is_file(), f"Source manifest is missing: {source_path}")
    source = contract.read_json(source_path)
    contract.require(source.get("schema") == SOURCE_SCHEMA, f"Expected {SOURCE_SCHEMA}")
    contract.require(source.get("layout_binding") == layout_binding()
                     and source.get("split_sha256") == contract.APPROVED_SPLIT_SHA256,
                     "Source manifest lacks the Dataset498 physical layout/approved split binding")
    contract.require(source.get("plans_sha256") == contract.PLANS_SHA256,
                     "Source manifest is not bound to archived plans")
    contract.require(source.get("prepared_data_plans_sha256") == contract.DATA_PLANS_SHA256
                     and source.get("geometry_contract") == contract.geometry_contract(),
                     "Source manifest is not bound to Dataset498 full-FOV geometry")
    full_plans, full_teacher = _full_teacher_preprocessing(config)
    cases = source.get("cases")
    contract.require(isinstance(cases, list) and cases, "Source manifest requires explicit cases")
    split = contract.read_json(dataset_root / "splits_final.json")
    roster = set(split[0]["train"] + split[0]["val"])
    contract.require({str(case.get("case_token")) for case in cases} == roster
                     and len(cases) == len(roster),
                     "Source case roster differs from the QC-bound Dataset498 split")
    contract.require(contract.file_sha(dataset_root / "splits_final.json") == contract.APPROVED_SPLIT_SHA256,
                     "Dataset498 split differs from the approved original fold")
    contract.require_frozen_case_roles(cases, split)
    audit_entry = contract.require_study_identity(source)
    _, audit_artifact = _require_bound_entry(audit_entry, source_path.parent, "cohort_identity_audit.artifact")
    for case in cases:
        _safe_token(case.get("case_token"), "case_token")
        _safe_token(case.get("group_token"), "group_token")
        pre = case.get("preprocessed")
        contract.require(isinstance(pre, Mapping) and pre.get("format") == "nnunet-full3c-v1"
                         and pre.get("data_plans_sha256") == contract.DATA_PLANS_SHA256,
                         "Every v6 case must bind the Dataset498 3C full-FOV cache")
        for field in ("full_data", "full_seg", "full_plans", "full_properties"):
            cache = _source_path(pre.get(field), source_path.parent, field)
            contract.require(cache.is_relative_to(dataset_root),
                             "Preprocessed cache must belong to the QC-bound Dataset498 release")
    cohort_audit = {"status": "PASS", "artifact": audit_artifact}
    metadata = {"schema": SCHEMA, "source_schema": SOURCE_SCHEMA, "dataset498_root": str(dataset_root),
                "student_preprocessing_qc": qc_binding, "split_sha256": contract.APPROVED_SPLIT_SHA256,
                "identity_scope": source["identity_scope"], "cohort_identity_audit": cohort_audit,
                "data_policy": _canonical(contract.DATA_POLICY), "full_teacher_preprocessing": full_teacher,
                "full_teacher_preprocessing_sha256": _hash_json(full_teacher["preprocessing"])}
    return cases, source_path, full_plans, metadata


def prepare(config: Mapping[str, Any]) -> dict[str, Any]:
    """Share the verified geometry, masks, label IDs and sampling code across both sources."""
    from .modality_layout import layout_binding

    local = config.get("schema") == contract.LOCAL_CONFIG
    if local:
        from .local import inputs
        cases, source_path, full_plans, metadata = inputs(config)
    else:
        cases, source_path, full_plans, metadata = _study_inputs(config)
    plans = contract.load_archived_plans()
    contract.assign_roles(cases)  # authoritative split and identity validation
    diagnostic = bool(config.get("diagnostic", False))
    diagnostic_patch = config.get("diagnostic_patch_size")
    if diagnostic_patch is not None:
        contract.require(diagnostic and isinstance(diagnostic_patch, list) and len(diagnostic_patch) == 3
                         and all(isinstance(v, int) and v > 0 for v in diagnostic_patch),
                         "Short patch is allowed only as a three-positive-integer diagnostic_patch_size")
    output_root = Path(str(config["output_root"])).resolve()
    contract.require(not (output_root / "manifest.json").exists(),
                     "Prepared manifest already exists; reuse it for training or prepare into a new output_root")
    output_root.mkdir(parents=True, exist_ok=True)
    prepared_cases = []
    for source_case in cases:
        case = copy.deepcopy(source_case)
        token = str(case["case_token"])
        arrays = (_preprocess_raw(case, source_path.parent, full_plans)
                  if case.get("preprocessed") is None
                  else _reuse_preprocessed(case, source_path.parent, full_plans))
        source_mode = ("independent_raw_rebuild" if case.get("preprocessed") is None
                       else "verified_preprocessed_reuse")
        data, y, ids, valid, cue_coverage, properties, source_bindings = arrays
        native_count = int(properties["native_component_count"])
        case_root = output_root / "cases" / ("case_" + hashlib.sha256(token.encode("ascii")).hexdigest()[:24])
        if local:
            contract.require(set(properties["original_gt_labels"]) <= {1}, "Expected a binary 0/1 mask")
            for record in source_bindings.values():
                source = Path(record["path"])
                record["fingerprint"] = _fingerprint(source)
                contract.require(contract.file_sha(source) == record["sha256"],
                                 "Raw input changed during preprocessing")
            data_path = case_root / "data.npy"
            data_entry = _save_array(data_path, data)
            pair_path = case_root / "pair_geometry.json"
            contract.atomic_json(pair_path, _canonical(properties["nnunet"]))
            properties["source_cache_properties"] = _artifact(pair_path)
        else:
            data_path = _source_path(source_case["preprocessed"]["full_data"], source_path.parent,
                                     "preprocessed.full_data")
            data_entry = _artifact(data_path)
        data_entry.update(shape=[3, *map(int, y.shape)], dtype="float32",
                          fingerprint=_fingerprint(data_path))
        outputs = {"data": data_entry,
                   "y": _save_array(case_root / "y.npy", y.astype(np.uint8, copy=False)),
                   "ids": _save_array(case_root / "ids.npy", ids.astype(np.uint32, copy=False)),
                   "valid": _save_array(case_root / "valid.npy", valid.astype(bool, copy=False)),
                   "cue_coverage": _save_array(case_root / "cue_coverage.npy",
                                                cue_coverage.astype(bool, copy=False))}
        outputs["data"].update(format="combined3-nnunet-v5", channels=["T1", "T2", "T1c"],
                               layout_binding=layout_binding())
        eligible = (ids > 0) & (y > 0) & valid
        flat_voxels = np.flatnonzero(eligible.reshape(-1)).astype(np.uint64)
        flat_ids = ids.reshape(-1)[flat_voxels].astype(np.uint32, copy=False)
        order = np.argsort(flat_ids, kind="stable")
        flat_voxels, flat_ids = flat_voxels[order], flat_ids[order]
        component_ids, counts = np.unique(flat_ids, return_counts=True)
        offsets = np.r_[0, np.cumsum(counts, dtype=np.uint64)].astype(np.uint64)
        outputs.update({
            "component_ids": _save_array(case_root / "component_ids.npy", component_ids.astype(np.uint32)),
            "component_offsets": _save_array(case_root / "component_offsets.npy", offsets),
            "component_voxels": _save_array(case_root / "component_voxels.npy", flat_voxels),
        })
        prop_path = case_root / "properties.json"
        contract.atomic_json(prop_path, _canonical(properties)); outputs["properties"] = _artifact(prop_path)
        prepared_cases.append({"case_token": token, "group_token": str(case["group_token"]),
            "split": str(case["split"]), "identity_provenance": _canonical(case["identity_provenance"]),
            "source_mode": source_mode, "source": source_bindings,
            "source_cache_properties": _canonical(properties["source_cache_properties"]),
            "source_case_sha256": _hash_json(case), "outputs": outputs, "paths": outputs,
            "properties": outputs["properties"],
            "geometry": {"shape": list(map(int, y.shape)),
                         "left_right_array_axis": int(properties["left_right_array_axis"]),
                         "effective_spacing": list(map(float, properties["nnunet"]["spacing_after_resampling"])),
                         "case_geometry_sha256": _hash_json(properties["nnunet"])},
            "label_telemetry": _telemetry(y, ids, valid, native_count,
                                           int(properties.get("ids_removed_outside_semantic", 0))),
            "native_component_count": native_count,
            "native_positive_voxel_count": int(properties["native_positive_voxel_count"]),
            "original_gt_labels": list(properties["original_gt_labels"]),
            "original_gt_label_to_native_ids": copy.deepcopy(
                properties["original_gt_label_to_native_ids"]),
            "native_id_to_original_gt_labels": copy.deepcopy(
                properties["native_id_to_original_gt_labels"]),
            "original_gt_source_sha256": str(properties["original_gt_source_sha256"])})
    preprocessing = _preprocessing_signature(full_plans)
    augmentation = {"schema": "nnunet-default-frozen-crpd-v1",
                    "implementation": "nnUNetTrainer.get_training_transforms",
                    "dummy_2d": True, "mirror_axes": [0, 1, 2], "cpu_threads": 1}
    prepared_roles = contract.assign_roles(prepared_cases)
    source_record = _artifact(source_path)
    if local:
        contract.require(source_record["sha256"] == metadata["split_sha256"], "CSV changed during preparation")
    manifest = {**metadata, "diagnostic": diagnostic, "prepared_root": str(output_root),
        "geometry_contract": contract.geometry_contract(),
        "prepared_data_plans_sha256": contract.DATA_PLANS_SHA256,
        "layout_binding": layout_binding(),
        "diagnostic_patch_size": diagnostic_patch, "plans_sha256": contract.PLANS_SHA256,
        "plans": _canonical(plans), "preprocessing": preprocessing,
        "preprocessing_sha256": _hash_json(preprocessing), "source_manifest": source_record,
        "dependency_sources": _dependency_sources(),
        "augmentation": augmentation,
        "augmentation_sha256": _hash_json(augmentation),
        "patch_size": list(plans["configurations"][_CFG]["patch_size"]),
        "native26_id_policy": "native_positive_gt_union_26cc_once_then_nearest_no_reassignment",
        "semantic_gt_policy": "finite_nonnegative_native_gt_positive_union_archived_order1_ids_clipped_to_semantic_positive",
        "cue_coverage_policy": "T1_T2_only_complete_preprocessing_spatial_and_sampled_filter_stencils_then_full_35x35_window",
        "confirmation_eligible": _confirmation_eligible(prepared_cases, metadata["identity_scope"], diagnostic),
        "confirmation_status": "eligibility_only_test_use_not_audited",
        "split_inventory": _split_inventory(prepared_cases),
        "teacher_exposure": _teacher_exposure(prepared_roles, local),
        "roles": _canonical(prepared_roles), "cases": prepared_cases,
        "case_count": len(prepared_cases)}
    contract.atomic_json(output_root / "manifest.json", manifest)
    schema = "rescuecue-local-admission-v1" if local else "rescuecue-dataset498-combined3-file-admission-v6-geometryA"
    admission = {"schema": schema,
        "status": "PASS", "manifest_sha256": contract.json_hash(manifest),
        "student_preprocessing_qc": metadata["student_preprocessing_qc"],
        "cases": {case["case_token"]: {key: case["outputs"]["data"][key]
                for key in ("path", "sha256", "bytes", "fingerprint")}
                for case in prepared_cases}}
    contract.atomic_json(output_root / "combined3_file_admission.json", admission)
    return manifest


def _load_manifest(value: Mapping[str, Any] | os.PathLike[str] | str) -> dict[str, Any]:
    result = copy.deepcopy(dict(value)) if isinstance(value, Mapping) else contract.read_json(Path(value))
    contract.validate_manifest(result, formal=False)
    plans = result.get("plans")
    contract.require(isinstance(plans, Mapping), "Prepared manifest lacks complete plans")
    contract.validate_plans(copy.deepcopy(dict(plans)))
    local = result["schema"] == contract.LOCAL_MANIFEST
    data_plans_path = (contract.PACKAGE / "assets/dataset498_data_plans.json" if local
                       else Path(result["dataset498_root"]) / "nnUNetPlans.json")
    contract.require(contract.file_sha(data_plans_path) == contract.DATA_PLANS_SHA256,
                     "Prepared Dataset498 data plans changed")
    data_plans = contract.read_json(data_plans_path)
    contract.require(result.get("prepared_data_plans_sha256") == contract.DATA_PLANS_SHA256
                     and result.get("preprocessing") == _preprocessing_signature(data_plans)
                     and result.get("preprocessing_sha256") == _hash_json(result["preprocessing"]),
                     "Prepared preprocessing metadata/hash changed")
    contract.require(result.get("augmentation_sha256") == _hash_json(result.get("augmentation")),
                     "Prepared augmentation hash changed")
    contract.require(result["augmentation"].get("cpu_threads") == 1, "Augmentation reduction thread policy differs")
    dependencies = _dependency_sources()
    contract.require(result.get("source_mode") != "trusted_existing_preprocessed",
                     "This release requires independent raw input verification")
    contract.require(result.get("dependency_sources") == dependencies,
                     "Audited preprocessing/augmentation helper source changed")
    scope = result.get("identity_scope")
    expected_confirmation = _confirmation_eligible(
        result.get("cases", []), scope, bool(result.get("diagnostic", False)))
    contract.require(scope == result["data_policy"]["identity_scope"]
                     and result.get("confirmation_eligible") is expected_confirmation,
                     "Prepared identity scope/confirmation eligibility changed")
    contract.require(result.get("confirmation_status") == "eligibility_only_test_use_not_audited",
                     "Prepared confirmation status changed")
    contract.require(result.get("split_inventory") == _split_inventory(result.get("cases", []))
                     and result.get("case_count") == len(result.get("cases", [])),
                     "Prepared split inventory/count changed")
    expected_exposure = _teacher_exposure(result["roles"], local)
    contract.require(result.get("teacher_exposure") == expected_exposure,
                     "Teacher/projector exposure record changed")
    return result


def map_native_sidecar(case: Mapping[str, Any], native_array: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Map immutable positive native IDs to a prepared case, one ID at a time.

    The one-ID mapping avoids interpolation through numeric ID values. IDs that
    vanish after the authoritative crop/resample are reported; any collision in
    the prepared grid is rejected instead of being resolved by overwrite order.
    """

    from .geometry import resample_side_maps_nearest

    outputs = case.get("outputs", {})
    prop_entry = outputs.get("properties", case.get("properties"))
    contract.require(isinstance(prop_entry, Mapping), "Prepared case lacks properties artifact")
    prop_path = Path(str(prop_entry.get("path", ""))).resolve()
    contract.require(prop_path.is_file() and contract.file_sha(prop_path) == prop_entry.get("sha256")
                     and prop_path.stat().st_size == int(prop_entry.get("bytes", -1)),
                     "Prepared properties changed")
    properties = contract.read_json(prop_path)
    source = np.asarray(native_array)
    expected_shape = tuple(map(int, properties["native_shape_zyx"]))
    contract.require(source.ndim == 3 and source.shape == expected_shape,
                     "Native sidecar shape differs from the source GT grid")
    contract.require(np.all(np.isfinite(source)) and np.array_equal(source, np.rint(source))
                     and np.all(source >= 0), "Native sidecar must be finite nonnegative integer")
    contract.require(float(np.max(source, initial=0)) <= float(np.iinfo(np.uint32).max),
                     "Native sidecar ID exceeds uint32")
    source = np.rint(source).astype(np.uint32, copy=False)
    source_ids = sorted(map(int, np.unique(source[source > 0]).tolist()))

    preprocessing = properties["preprocessing"]
    from .case_geometry import validate_case_geometry
    data_plans = contract.read_json(contract.PACKAGE / "assets" / "dataset498_data_plans.json")
    contract.geometry_contract()
    case_geometry = validate_case_geometry(properties["nnunet"], data_plans,
        properties["native_shape_zyx"], properties["nnunet"]["spacing"])
    transpose = tuple(map(int, preprocessing["transpose_forward"]))
    transposed = source.transpose(transpose)
    slices = tuple(slice(int(lo), int(hi))
                   for lo, hi in properties["nnunet"]["bbox_used_for_cropping"])
    cropped = transposed[slices]
    target_shape = tuple(map(int, properties["preprocessed_shape"]))
    original_spacing = [float(properties["nnunet"]["spacing"][i]) for i in transpose]
    target_spacing = list(map(float, case_geometry["spacing_after_resampling"]))
    force_separate_z = preprocessing["resampling_fn_seg_kwargs"].get("force_separate_z")
    mapped = np.zeros(target_shape, dtype=np.uint32)
    represented, vanished = [], []
    valid_source = np.ones(cropped.shape, dtype=bool)
    for native_id in source_ids:
        mapped_mask, _ = resample_side_maps_nearest(
            (cropped == native_id).astype(np.uint32), valid_source, target_shape,
            original_spacing, target_spacing, force_separate_z=force_separate_z)
        support = mapped_mask > 0
        if not np.any(support):
            vanished.append(native_id)
            continue
        contract.require(not np.any((mapped > 0) & support),
                         f"Native sidecar IDs collide after mapping: {native_id}")
        mapped[support] = np.uint32(native_id)
        represented.append(native_id)
    report = {"source_ids": source_ids, "represented_ids": represented,
              "vanished_ids": vanished, "source_shape": list(expected_shape),
              "mapped_shape": list(target_shape)}
    return mapped, report


def _merged_case(base: Mapping[str, Any], supplied: Mapping[str, Any]) -> dict[str, Any]:
    allowed_extra = {"rescue_native_ids", "mining_bank_binding"}
    contract.require(set(base) <= set(supplied) and set(supplied) <= (set(base) | allowed_extra),
                     "Merged mining case changed prepared case fields")
    for key, value in base.items():
        if key in ("outputs", "paths"):
            continue
        contract.require(_canonical(supplied.get(key)) == _canonical(value),
                         f"Merged mining case changed prepared field {key}")
    base_outputs, supplied_outputs = base["outputs"], supplied.get("outputs")
    contract.require(isinstance(supplied_outputs, Mapping)
                     and set(base_outputs) <= set(supplied_outputs)
                     and set(supplied_outputs) <= (set(base_outputs) | {"hard_ids"}),
                     "Merged mining case changed prepared outputs")
    for name, entry in base_outputs.items():
        contract.require(_canonical(supplied_outputs.get(name)) == _canonical(entry),
                         f"Merged mining case changed prepared output {name}")
    supplied_paths = supplied.get("paths")
    contract.require(isinstance(supplied_paths, Mapping)
                     and set(base["paths"]) <= set(supplied_paths)
                     and set(supplied_paths) <= (set(base["paths"]) | {"hard_ids"}),
                     "Merged mining case changed prepared paths")
    for name, entry in base["paths"].items():
        contract.require(_canonical(supplied_paths.get(name)) == _canonical(entry),
                         f"Merged mining case changed prepared path {name}")
    if "hard_ids" in supplied_paths:
        contract.require(_canonical(supplied_paths["hard_ids"]) ==
                         _canonical(supplied_outputs.get("hard_ids")),
                         "Merged hard_ids outputs/paths aliases differ")
    rescue = supplied.get("rescue_native_ids", [])
    valid_rescue = (isinstance(rescue, list)
                    and all(isinstance(i, int) and 0 < i <= int(base["native_component_count"])
                            for i in rescue))
    contract.require(valid_rescue and rescue == sorted(set(rescue)),
                     "rescue_native_ids must be sorted unique native GT IDs")
    has_bank = "hard_ids" in supplied_outputs or "rescue_native_ids" in supplied
    binding = supplied.get("mining_bank_binding")
    contract.require(not has_bank or (isinstance(binding, Mapping) and bool(binding)),
                     "Mining sidecars require mining_bank_binding")
    # Prepared manifests created in memory retain the historical paths=outputs
    # alias, whereas a JSON round trip necessarily separates those mappings.
    # Normalize both representations after validating every prepared entry so
    # an immutable mining bank has one stable resume binding in either path.
    result = copy.deepcopy(dict(supplied))
    result["outputs"] = copy.deepcopy(dict(supplied_outputs))
    result["paths"] = result["outputs"]
    return result


def _case_lookup(manifest: Mapping[str, Any], cases: Sequence[Any] | None) -> list[Mapping[str, Any]]:
    indexed = {str(case["case_token"]): case for case in manifest["cases"]}
    supplied_cases = None if cases is None else list(cases)
    tokens = (sorted(indexed) if supplied_cases is None else
              [str(c.get("case_token")) if isinstance(c, Mapping) else str(c) for c in supplied_cases])
    contract.require(bool(tokens) and len(tokens) == len(set(tokens)) and all(t in indexed for t in tokens),
                     "Stream cases must be nonempty, unique, and present")
    if supplied_cases is not None and any(isinstance(c, Mapping) for c in supplied_cases):
        contract.require(all(isinstance(c, Mapping) for c in supplied_cases),
                         "Stream case selection cannot mix records and tokens")
        selected = [_merged_case(indexed[token], supplied) for token, supplied in zip(tokens, supplied_cases)]
    else:
        selected = [indexed[token] for token in tokens]
    for case in selected:  # fail before workers start
        for name in ("data", "y", "ids", "valid", "cue_coverage",
                     "component_ids", "component_offsets", "component_voxels"):
            entry = case["outputs"][name]
            if name == "data" and entry.get("format") == "combined3-nnunet-v5":
                path = Path(entry["path"])
                contract.require(_fingerprint(path) == entry.get("fingerprint"),
                                 "Combined3 source fingerprint changed after offline admission")
                mapped = np.load(path, mmap_mode="r", allow_pickle=False)
                contract.require(mapped.shape == tuple(entry["shape"])
                                 and mapped.dtype == np.float32,
                                 "Combined3 source header changed")
                del mapped
                continue
            _load_array_artifact(entry, f"{case['case_token']}.{name}")
        if "hard_ids" in case["outputs"]:
            hard = _load_array_artifact(case["outputs"]["hard_ids"], f"{case['case_token']}.hard_ids")
            contract.require(hard.dtype == np.uint32
                             and tuple(hard.shape) == tuple(case["geometry"]["shape"]),
                             "Prepared hard_ids must be uint32 on the prepared grid")
        entry = case["outputs"]["properties"]; path = Path(entry["path"])
        contract.require(path.is_file() and contract.file_sha(path) == entry["sha256"]
                         and path.stat().st_size == int(entry["bytes"]), "Prepared properties changed")
    return selected


def _patch_size(manifest: Mapping[str, Any]) -> tuple[int, int, int]:
    archived = tuple(map(int, manifest["plans"]["configurations"][_CFG]["patch_size"]))
    contract.require(archived == (16, 512, 512), "Archived full patch changed")
    short = manifest.get("diagnostic_patch_size")
    if short is not None:
        contract.require(bool(manifest.get("diagnostic")), "Formal manifest cannot use shortened patches")
        return tuple(map(int, short))
    return archived


def _initial_patch_size(final_patch: Sequence[int]) -> tuple[int, int, int]:
    from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
    rotation = (-np.pi, np.pi)
    initial = get_patch_size(np.asarray(final_patch), rotation, rotation, rotation, (0.85, 1.25))
    initial[0] = int(final_patch[0])
    return tuple(map(int, initial))


def _training_transforms(final_patch: Sequence[int]):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    key = tuple(map(int, final_patch))
    if key in _TRANSFORM_CACHE:
        return _TRANSFORM_CACHE[key]
    result = nnUNetTrainer.get_training_transforms(key, (-np.pi, np.pi), None,
        (0, 1, 2), True, use_mask_for_norm=[False, False, False], is_cascaded=False,
        foreground_labels=(1,), regions=None, ignore_label=None)
    _TRANSFORM_CACHE[key] = result
    return result


def _load_case(case: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                   np.ndarray, np.ndarray]:
    # Constructor preflight verifies every hash once. Sampling then uses
    # read-only mmap and does not re-hash multi-gigabyte case arrays per step.
    def read(name: str) -> np.ndarray:
        if name == "data" and case["outputs"][name].get("format") == "combined3-nnunet-v5":
            entry = case["outputs"][name]
            from .modality_layout import layout_binding
            contract.require(entry.get("channels") == ["T1", "T2", "T1c"]
                             and entry.get("layout_binding") == layout_binding(),
                             "Combined3 case channel declaration differs")
            mapped = np.load(Path(entry["path"]), mmap_mode="r", allow_pickle=False)
            contract.require(_fingerprint(Path(entry["path"])) == entry.get("fingerprint"),
                             "Combined3 source changed during Student/Teacher sampling")
            contract.require(mapped.ndim == 4 and mapped.shape[0] == 3
                             and mapped.dtype == np.float32,
                             "Combined3 source must be float32 [T1,T2,T1c,D,H,W]")
            return _Combined3LogicalView(mapped)
        if case["outputs"][name].get("format") == lossless_arrays.FORMAT:
            return lossless_arrays.load(case["outputs"][name])
        return np.asarray(np.load(Path(case["outputs"][name]["path"]), mmap_mode="r", allow_pickle=False))
    data, y, ids, valid = read("data"), read("y"), read("ids"), read("valid")
    cue_coverage = read("cue_coverage")
    hard_ids = read("hard_ids") if "hard_ids" in case["outputs"] else np.zeros_like(ids)
    contract.require(data.ndim == 4 and data.shape[0] == 3 and data.shape[1:] == y.shape
                     and ids.shape == y.shape and valid.shape == y.shape
                     and cue_coverage.shape == y.shape and hard_ids.shape == y.shape,
                     "Prepared shapes differ")
    contract.require(data.dtype == np.float32 and y.dtype == np.uint8
                     and ids.dtype == np.uint32 and valid.dtype == np.bool_
                     and cue_coverage.dtype == np.bool_ and hard_ids.dtype == np.uint32,
                     "Prepared array dtypes differ from CRPD contract")
    return data, y, ids, valid, cue_coverage, hard_ids


def _component_index(case: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def read(name: str) -> np.ndarray:
        if case["outputs"][name].get("format") == lossless_arrays.FORMAT:
            return lossless_arrays.load(case["outputs"][name])
        return np.asarray(np.load(Path(case["outputs"][name]["path"]), mmap_mode="r", allow_pickle=False))
    ids, offsets, voxels = read("component_ids"), read("component_offsets"), read("component_voxels")
    contract.require(ids.dtype == np.uint32 and offsets.dtype == np.uint64 and voxels.dtype == np.uint64
                     and offsets.shape == (len(ids) + 1,) and int(offsets[-1]) == len(voxels)
                     and np.all(np.diff(offsets) > 0) and np.all(np.diff(ids.astype(np.int64)) > 0),
                     "Prepared component index is inconsistent")
    return ids, offsets, voxels


def _bbox(shape: Sequence[int], initial: Sequence[int], final: Sequence[int], rng: np.random.Generator,
          component_ids: np.ndarray, component_offsets: np.ndarray, component_voxels: np.ndarray,
          force: bool):
    need = np.asarray(initial) - np.asarray(final); shape_a = np.asarray(shape)
    for axis in range(3):
        if need[axis] + shape_a[axis] < initial[axis]: need[axis] = initial[axis] - shape_a[axis]
    lower = -need // 2
    upper = shape_a + need // 2 + need % 2 - np.asarray(initial)
    chosen = None
    if force and component_ids.size:
        position = int(rng.integers(component_ids.size)); chosen = int(component_ids[position])
        start, stop = int(component_offsets[position]), int(component_offsets[position + 1])
        flat = int(component_voxels[int(rng.integers(start, stop))])
        voxel = np.asarray(np.unravel_index(flat, tuple(map(int, shape))))
        lbs = [max(int(lower[i]), int(voxel[i]) - int(initial[i]) // 2) for i in range(3)]
        forced = True
    else:
        lbs = [int(rng.integers(int(lower[i]), int(upper[i]) + 1)) for i in range(3)]
        forced = False
    return lbs, [lbs[i] + int(initial[i]) for i in range(3)], forced, chosen


def _crop_pad(array: np.ndarray, lbs: Sequence[int], ubs: Sequence[int], value: Any) -> np.ndarray:
    shape = array.shape[1:]; valid_l = np.maximum(lbs, 0); valid_u = np.minimum(ubs, shape)
    slices = (slice(None),) + tuple(slice(int(lo), int(hi)) for lo, hi in zip(valid_l, valid_u))
    padding = tuple((-min(0, int(lo)), max(0, int(hi) - int(size)))
                    for lo, hi, size in zip(lbs, ubs, shape))
    cropped = np.asarray(array[slices])
    if isinstance(value, (int, np.integer)) and int(value) < 0 and np.issubdtype(cropped.dtype, np.unsignedinteger):
        cropped = cropped.astype(np.int16, copy=False)
    return np.pad(cropped, ((0, 0), *padding), mode="constant", constant_values=value)


def _record(cases: Sequence[Mapping[str, Any]], step: int, seed: int,
            final_patch: Sequence[int], augment: bool):
    rng = np.random.default_rng(_stable_seed(seed, step, "index"))
    case = cases[int(rng.integers(len(cases)))]
    component_ids, offsets, voxels = _component_index(case)
    force_draw = bool(rng.random() < contract.RECIPE["foreground_probability"])
    initial = _initial_patch_size(final_patch) if augment else tuple(map(int, final_patch))
    shape = tuple(map(int, case["geometry"]["shape"]))
    lbs, ubs, forced, chosen = _bbox(shape, initial, final_patch, rng,
                                     component_ids, offsets, voxels, force_draw)
    record = {"case_token": case["case_token"], "step": int(step), "seed": int(seed),
        "patch_size": list(map(int, final_patch)), "initial_patch_size": list(initial),
        "bbox_lbs": lbs, "bbox_ubs": ubs, "force_draw": force_draw,
        "forced_positive": forced, "native_id": chosen, "augment": bool(augment),
        "augmentation_seed": _stable_seed(seed, step, case["case_token"], "augmentation")}
    return case, record


def _diagnostic_record(case: Mapping[str, Any], index: int, seed: int, patch: Sequence[int]):
    component_ids, offsets, voxels = _component_index(case)
    force = bool(index < 4 and component_ids.size)
    rng = np.random.default_rng(_stable_seed(seed, case["case_token"], index, "diagnostic"))
    shape = tuple(map(int, case["geometry"]["shape"]))
    lbs, ubs, forced, chosen = _bbox(shape, patch, patch, rng,
                                     component_ids, offsets, voxels, force)
    return {"case_token": case["case_token"], "step": index, "seed": seed,
        "patch_size": list(map(int, patch)), "initial_patch_size": list(map(int, patch)),
        "bbox_lbs": lbs, "bbox_ubs": ubs, "force_draw": force,
        "forced_positive": forced, "native_id": chosen, "augment": False, "augmentation_seed": None}


def _materialize(task: tuple[Mapping[str, Any], Mapping[str, Any], bool]) -> dict[str, Any]:
    from .geometry import _apply_common_transforms_with_sidecars, _isolated_rng
    # Torch's CPU reductions can change their low bits with thread count.
    # Fix this for main-process and worker augmentation before comparing them.
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    case, record, include_privileged = task
    data, y, ids, valid, cue_coverage, hard_ids = _load_case(case)
    lbs, ubs = record["bbox_lbs"], record["bbox_ubs"]
    # Student augmentation touches only the two observable modalities. The
    # Shared Teacher consumes this exact augmented tensor inside StageRunner.
    image = _crop_pad(data if include_privileged else data[:2], lbs, ubs, 0)
    semantic = _crop_pad(y[None], lbs, ubs, -1)
    id_crop = _crop_pad(ids[None], lbs, ubs, 0); valid_crop = _crop_pad(valid[None], lbs, ubs, False)
    cue_crop = _crop_pad(cue_coverage[None], lbs, ubs, False)
    hard_crop = _crop_pad(hard_ids[None], lbs, ubs, 0)
    trace = {"spatial": [], "mirror_axes": []}
    if record["augment"]:
        with _isolated_rng(int(record["augmentation_seed"])):
            image_t, semantic_t, ids_t, valid_t, cue_t, hard_t, trace = \
                _apply_common_transforms_with_sidecars(
                    image, semantic, id_crop, valid_crop, cue_crop, hard_crop,
                    _training_transforms(record["patch_size"]))
    else:
        image_t = torch.from_numpy(np.array(image, copy=True)).float()
        semantic_t = torch.from_numpy(np.array(semantic, dtype=np.int64, copy=True))
        ids_t = torch.from_numpy(np.array(id_crop, dtype=np.int64, copy=True))
        valid_t = torch.from_numpy(np.array(valid_crop, copy=True)).bool()
        cue_t = torch.from_numpy(np.array(cue_crop, copy=True)).bool()
        hard_t = torch.from_numpy(np.array(hard_crop, dtype=np.int64, copy=True))
    semantic_t = semantic_t[0].long(); ids_t = ids_t[0].long(); valid_t = valid_t[0].bool()
    cue_t = cue_t[0].bool(); hard_t = hard_t[0].long()
    semantic_positive = semantic_t > 0
    positive_without_validity = int((semantic_positive & ~valid_t).sum())
    valid_t = valid_t | semantic_positive
    telemetry = {
        "semantic_fg_without_native_id": int((semantic_positive & valid_t & (ids_t == 0)).sum()),
        "ids_outside_semantic": int(((ids_t > 0) & ~(semantic_positive & valid_t)).sum()),
        "invalid_voxels": int((~valid_t).sum()),
        "semantic_positive_preserved_outside_nearest_validity": positive_without_validity,
    }
    y_t = semantic_positive.long()
    ids_t = torch.where((y_t > 0) & valid_t, ids_t, torch.zeros_like(ids_t))
    rescue_ids = tuple(map(int, case.get("rescue_native_ids", ())))
    rescue_t = torch.zeros_like(y_t, dtype=torch.bool)
    for native_id in rescue_ids:
        rescue_t |= ids_t == native_id
    selected = image_t if include_privileged else image_t[:2]
    contract.require(selected.shape[0] == (3 if include_privileged else 2), "Channel selection failed")
    sampling_telemetry = {
        "force_request": bool(record["force_draw"]),
        "foreground_center_selected": bool(record["forced_positive"]),
        "actual_foreground_after_augmentation": bool(y_t.any()),
        "policy": "per_patch_bernoulli_0.7_then_component_center_if_available",
    }
    return {"data": selected.contiguous(), "y": y_t.contiguous(), "ids": ids_t.contiguous(),
        "valid": valid_t.contiguous(), "cue_coverage": cue_t.contiguous(),
        "rescue": rescue_t.contiguous(), "hard_ids": hard_t.contiguous(),
        "case_token": str(case["case_token"]),
        "group_token": str(case["group_token"]), "sample_token": _hash_json(record),
        "record": _canonical(record), "augmentation_trace": _canonical(trace),
        "label_telemetry": telemetry, "sampling_telemetry": sampling_telemetry,
        "forced_positive": bool(record["forced_positive"])}


def _retry_empty_valid_record(case, original, retry):
    """Redraw only crop/augmentation, retaining case and foreground request."""
    rng = np.random.default_rng(_stable_seed(
        original["seed"], original["step"], case["case_token"], "empty_valid_retry", retry))
    component_ids, offsets, voxels = _component_index(case)
    lbs, ubs, forced, chosen = _bbox(case["geometry"]["shape"],
        original["initial_patch_size"], original["patch_size"], rng,
        component_ids, offsets, voxels, bool(original["force_draw"]))
    record = dict(original, bbox_lbs=lbs, bbox_ubs=ubs,
        forced_positive=forced, native_id=chosen, empty_valid_retry=int(retry),
        rejected_sample_token=_hash_json(original))
    if original["augment"]:
        record["augmentation_seed"] = _stable_seed(original["seed"], original["step"],
            case["case_token"], "augmentation_empty_valid_retry", retry)
    return record


def _materialize_index(task: tuple[Sequence[Mapping[str, Any]], int, int, Sequence[int], bool, bool]):
    cases, step, seed, patch_size, augment, include_privileged = task
    case, original = _record(cases, step, seed, patch_size, augment)
    batch = _materialize((case, original, include_privileged))
    if bool(batch["valid"].any()):
        return batch  # Preserve every originally valid sample, token and RNG draw.
    arrays = _load_case(case)
    contract.require(bool(np.any(arrays[3]) or np.any(arrays[1] > 0)),
        f"Case has no valid supervision: {case['case_token']} at stream index {step}")
    del arrays
    for retry in range(1, 65):
        record = _retry_empty_valid_record(case, original, retry)
        batch = _materialize((case, record, include_privileged))
        if bool(batch["valid"].any()):
            batch["sampling_telemetry"].update(empty_valid_retries=retry,
                rejected_sample_token=_hash_json(original),
                empty_valid_policy="same_case_same_foreground_request_deterministic_crop_augmentation_retry_v1")
            return batch
    raise contract.CRPDContractError(
        f"No valid supervised patch after 64 same-case retries: {case['case_token']} "
        f"at stream index {step}; original bbox={original['bbox_lbs']}..{original['bbox_ubs']}")


def _worker_init(cases, seed, patch_size, augment, include_privileged):
    global _WORKER_CONTEXT
    torch.set_num_threads(1)
    _WORKER_CONTEXT = (cases, seed, patch_size, augment, include_privileged)


def _worker_step(step: int):
    if _WORKER_CONTEXT is None:
        raise RuntimeError("CRPD data worker was not initialized")
    cases, seed, patch_size, augment, include_privileged = _WORKER_CONTEXT
    return _materialize_index((cases, step, seed, patch_size, augment, include_privileged))


class IndexedBatchStream:
    """Infinite index-defined stream with ordered bounded process prefetch."""
    def __init__(self, manifest, cases, seed, workers=0, prefetch=2, pin_memory=False,
                 augment=True, start_step=0, include_privileged=True):
        self.manifest = _load_manifest(manifest); self.cases = _case_lookup(self.manifest, cases)
        self.seed, self.workers, self.prefetch = int(seed), int(workers), int(prefetch)
        self.pin_memory, self.augment = bool(pin_memory), bool(augment)
        self.include_privileged, self.step = bool(include_privileged), int(start_step)
        contract.require(self.workers >= 0 and self.prefetch >= 1 and self.step >= 0, "Invalid stream arguments")
        self.patch_size = _patch_size(self.manifest)
        self._executor = (ProcessPoolExecutor(max_workers=self.workers, initializer=_worker_init,
            initargs=(self.cases, self.seed, self.patch_size, self.augment, self.include_privileged))
            if self.workers else None)
        self._futures = {}; self._closed = False

    def __iter__(self): return self
    def _task(self, step):
        return self.cases, step, self.seed, self.patch_size, self.augment, self.include_privileged
    def _fill(self):
        if self._executor is None: return
        capacity = max(1, self.workers * self.prefetch); queued = self.step
        while len(self._futures) < capacity:
            if queued not in self._futures:
                self._futures[queued] = self._executor.submit(_worker_step, queued)
            queued += 1
    def __next__(self):
        if self._closed: raise RuntimeError("Stream is closed")
        item = _materialize_index(self._task(self.step)) if self._executor is None else None
        if self._executor is not None:
            self._fill(); item = self._futures.pop(self.step).result()
        self.step += 1; self._fill()
        for name in ("data", "y", "ids", "valid", "cue_coverage", "rescue", "hard_ids"):
            item[name] = item[name].unsqueeze(0)
            if self.pin_memory and torch.cuda.is_available(): item[name] = item[name].pin_memory()
        return item
    def state_dict(self):
        return {"schema": STREAM_SCHEMA, "seed": self.seed, "step": self.step,
            "augment": self.augment, "cases": [c["case_token"] for c in self.cases],
            "include_privileged": self.include_privileged, "patch_size": list(self.patch_size),
            "manifest_sha256": _hash_json(self.manifest),
            "case_bindings_sha256": _hash_json(self.cases)}
    def load_state_dict(self, state):
        contract.require(state.get("schema") == STREAM_SCHEMA, "Invalid stream state schema")
        expected = self.state_dict()
        for key in ("seed", "augment", "cases", "include_privileged", "patch_size",
                    "manifest_sha256", "case_bindings_sha256"):
            contract.require(state.get(key) == expected[key], f"Stream state {key} mismatch")
        contract.require(int(state.get("step", -1)) >= 0, "Invalid resume step")
        for future in self._futures.values(): future.cancel()
        self._futures.clear(); self.step = int(state["step"])
    def close(self):
        if self._closed: return
        self._closed = True
        for future in self._futures.values(): future.cancel()
        self._futures.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True); self._executor = None
    def __enter__(self): return self
    def __exit__(self, *_): self.close()
    def __del__(self):
        try: self.close()
        except Exception: pass


def diagnostic_batches(manifest, cases, seed=20260917, include_privileged=True) -> Iterable[dict[str, Any]]:
    """Yield eight fixed patches and paired LR array-axis views for every case."""
    loaded = _load_manifest(manifest); selected = _case_lookup(loaded, cases); patch = _patch_size(loaded)
    for case in selected:
        lr_axis = int(case["geometry"]["left_right_array_axis"])
        contract.require(lr_axis in (0, 1, 2), "Invalid physical LR array axis")
        for patch_index in range(8):
            base = _materialize((case, _diagnostic_record(case, patch_index, seed, patch), include_privileged))
            for view in ("base", "flip"):
                item = copy.deepcopy(base)
                if view == "flip":
                    for name in ("data", "y", "ids", "valid", "cue_coverage", "rescue", "hard_ids"):
                        item[name] = torch.flip(item[name], dims=(lr_axis + (1 if name == "data" else 0),)).contiguous()
                for name in ("data", "y", "ids", "valid", "cue_coverage", "rescue", "hard_ids"):
                    item[name] = item[name].unsqueeze(0)
                item.update({"view": view, "patch_index": patch_index,
                             "case_token": str(case["case_token"]), "left_right_array_axis": lr_axis})
                yield item


__all__ = ["IndexedBatchStream", "diagnostic_batches", "map_native_sidecar", "prepare"]
