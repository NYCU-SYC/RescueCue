"""Immutable scientific constants, lineage, and atomic CRPD state I/O."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import re
import tempfile
from pathlib import Path

PLANS_SHA256 = "4858864069904bd28c14fb66c41283fbf409b74e690d182a31e0d9790a325e93"
APPROVED_SPLIT_SHA256 = "5647adaf3eb84be4eb9cd703f7b11f01736d09b75ed187b68be274de5c66f569"
PACKAGE = Path(__file__).resolve().parent
SCHEMA = "crpd-rescuecue-dataset498-combined3-v6-geometryA"
PROTOCOL_ID = "rescuecue-dataset498-combined3-t1t2-student-v6-geometryA"
SPATIAL_POLICY = "full_fov_fixed512_v1"
DATA_PLANS_SHA256 = "dc37c5a3ef0521fdb1c547f06559a3ddf7bc6dca958ed0072371af6bb84a876e"
GEOMETRY_SCHEMA = "rescuecue-dataset498-case-geometry-v6-geometryA"
TEACHER_SCHEDULER = "update_poly"
PATCH_SAMPLING_POLICY = "per_patch_bernoulli_0.7_then_component_center_if_available"
TEACHER_MINING_INFERENCE = {
    "tile_step_size": 0.5, "gaussian": True, "mirroring": True,
    "mirror_axes": [0, 1, 2], "tta_views": 8,
    "tta_aggregation": "mean_unflipped_patch_logits_float32",
    "logit_accumulator_dtype": "float32", "temperature": 1.0,
    "resample": "softmax_then_probability_order1_order_z0", "threshold": 0.5,
}
DATA_POLICY = {"method": SCHEMA, "protocol_id": PROTOCOL_ID,
               "spatial_preprocessing": SPATIAL_POLICY,
               "geometry_schema": GEOMETRY_SCHEMA,
               "model_plans_sha256": PLANS_SHA256,
               "prepared_data_plans_sha256": DATA_PLANS_SHA256,
               "effective_spacing": "per_case_original_spacing_times_shape_over_prepared_shape",
               "patch_sampling": PATCH_SAMPLING_POLICY,
               "identity_scope": "verified_patient",
               "rotations": 1, "cross_fitting": False,
               "teacher_fit_split": "same_dataset498_frozen_fold0_U", "mining_fit_split": "U", "projector_fit_split": "U", "student_fit_split": "U",
               "monitor_split": "V", "monitor_is_out_of_fit": True,
               "held_out_splits": ["V", "T"],
               "teacher_pretraining": "new_dataset498_v6_geometryA_full3c_and_shared2c_bundles",
               "teacher_initialization_matched": False,
               "paired_tensor_channels": ["T1", "T2", "T1c"],
               "physical_dataset498_channels": ["T1", "T2", "T1c"],
               "student_physical_indices": [0, 1], "full_physical_indices": [0, 2, 1],
               "approved_split_sha256": APPROVED_SPLIT_SHA256,
               "full_view_indices": [0, 2, 1], "shared_student_view_indices": [0, 1]}
TOTAL_STEPS = 125000
EPOCHS = 500
STEPS_PER_EPOCH = 250
PROJECTOR_STEPS = 12000
ROLE_SEED = 20260917
STUDENT_SEED = 17
STUDENT_SEEDS = (STUDENT_SEED,)
METHOD_DEFAULTS = {"cues": True, "rescue_priority": True, "hard_priority": True,
                   "segmentation_only": False}
CUE_POLICY = {"schema": "crpd-rc-pretrained-local-cues-v1", "windows": [9, 21, 35],
              "epsilon": 1e-6, "variance": "population_clamp_nonnegative",
              "grid": "augmented_preprocessed_in_plane", "coverage": "T1_T2_geometry_only_full35",
              "features_per_modality": ["near_contrast", "far_contrast", "log_variance_ratio", "four_neighbor_energy"],
              "bounded": "tanh", "invalid": "eight_exact_zeros", "dtype": "float32"}
MATCHING_POLICY = {"schema": "crpd-rc-pretrained-native-matching-v1", "connectivity": 26,
                   "threshold": 0.5, "iou_min": 0.20, "iou_comparator": ">=",
                   "optimization": ["cardinality", "total_iou", "lexicographic_assignment"],
                   "gt": "positive_label_union", "min_voxels": 1, "gt_guided_demerge": False,
                   "unmatched_predictions": "all_are_FP", "hard_background_distance_mm": 2.0,
                   "distance_comparator": ">"}
PAIRED_CHANNELS = ["T1", "T2", "T1c"]
VIEW_INDICES = {"student": [0, 1], "shared": [0, 1], "full": [0, 2, 1]}
CHANNELS = {"student": ["T1", "T2"], "shared": ["T1", "T2"], "full": ["T1", "T1c", "T2"]}
RECIPE = {
    "data_policy": DATA_POLICY,
    "epochs": 500, "steps_per_epoch": 250, "global_batch": 1,
    "initial_lr": 0.0005, "momentum": 0.99, "nesterov": True, "weight_decay": 3e-5,
    "poly_power": 0.9, "scheduler_timing": "before_epoch", "student_grad_clip": 12.0,
    "deep_supervision": [2 / 3, 1 / 3, 0.0], "dice_smooth": 1e-5,
    "projector_steps": 12000, "projector_samples": 8192, "projector_lr": 1e-3,
    "projector_decay": 1e-4, "projector_betas": [0.9, 0.999], "projector_eps": 1e-8,
    "projector_grad_clip": 5.0, "delta": 0.01, "probability_eps": 1e-4,
    "rms_eps": 1e-6, "lambda_max": 0.25, "warmup_epochs": 50, "ramp_epochs": 50,
    "foreground_probability": 0.7, "patch_sampling": PATCH_SAMPLING_POLICY,
    "native_connectivity": 26,
    "network_autocast": "float16_cuda", "objective_dtype": "float32",
    "student_seeds": list(STUDENT_SEEDS), "role_seed": ROLE_SEED,
    "teacher_initialization_policy": "view_specific",
    "cue_policy": CUE_POLICY, "matching_policy": MATCHING_POLICY,
    "rescue_weight": 2.0, "hard_background_fraction": 0.5,
    # The published Student uses the same eight-view operator as teacher mining.
    "inference": copy.deepcopy(TEACHER_MINING_INFERENCE),
}


class CRPDContractError(RuntimeError):
    pass


METHOD_NAME = "RescueCue"
LOCAL_CONFIG = "rescuecue-local-v1"
LOCAL_MANIFEST = "rescuecue-local-prepared-v1"
STUDY_CONFIG = "crpd-rescuecue-dataset498-combined3-config-v6-geometryA"


def local_policy(digest):
    """Keep private study provenance out of independent training and exports."""
    require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "Invalid local split digest")
    policy = copy.deepcopy(DATA_POLICY)
    del policy["approved_split_sha256"]
    policy.update(method=METHOD_NAME, protocol_id=LOCAL_CONFIG, split_sha256=digest,
                  identity_scope="declared_patient", teacher_fit_split="declared_local_train",
                  teacher_pretraining="supervised_with_declared_roster",
                  monitor_split="V", monitor_is_out_of_fit=True, held_out_splits=["V"],
                  teacher_roster_provenance="declared_not_independently_audited",
                  independent_test=False)
    return policy


def validate_policy(policy):
    if policy != DATA_POLICY:
        require(isinstance(policy, dict) and policy == local_policy(policy.get("split_sha256")),
                "Unexpected training data policy")
    return policy


def recipe_for(policy):
    return dict(RECIPE, data_policy=validate_policy(policy),
                teacher_initialization_seed={view: initialization_seed(view) for view in ("full", "shared")})


def check_config_binding(config, manifest):
    local = config.get("schema") == LOCAL_CONFIG
    require(local == (manifest.get("schema") == LOCAL_MANIFEST), "Study and local artifacts cannot be mixed")
    if local:
        require(Path(config["raw_root"]).resolve() == Path(manifest["raw_root"])
                and Path(config["splits_csv"]).resolve() == Path(manifest["source_manifest"]["path"])
                and config["recipe"] == recipe_for(manifest["data_policy"]),
                "Input root or split file changed since preparation")


def method_config(config):
    supplied = config.get("method", {})
    require(isinstance(supplied, dict) and set(supplied) <= set(METHOD_DEFAULTS), "Unknown method switch")
    require(all(type(v) is bool for v in supplied.values()), "Method switches must be Boolean")
    result = dict(METHOD_DEFAULTS, **supplied)
    require(result == METHOD_DEFAULTS and not config.get("ablation"),
            "Only the full RescueCue method is supported")
    return result


def initialization_seed(view):
    require(view in ("full", "shared", "projector"), "Unknown initialization view")
    if view == "shared":
        # Derive an independent initialization stream without advancing the data sampler.
        import torch
        rng = torch.Generator(device="cpu").manual_seed(STUDENT_SEED)
        return int(torch.empty((), dtype=torch.int64).random_(generator=rng))
    return ROLE_SEED if view == "full" else ROLE_SEED + 3


def require(condition, message):
    if not condition:
        raise CRPDContractError(message)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def _atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, obj):
    encoded = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(encoded))


def atomic_torch_save(path, obj):
    import torch
    _atomic_write(path, lambda stream: torch.save(obj, stream))


def load_archived_plans():
    path = PACKAGE / "assets" / "plans.json"
    require(path.is_file(), "The bundled archived model plans.json is missing; restore the CRPD release.")
    require(file_sha(path) == PLANS_SHA256, "Archived plans byte SHA256 differs from the locked model plans.")
    result = read_json(path)
    validate_plans(result)
    return result


def validate_plans(plans):
    reference_path = PACKAGE / "assets" / "plans.json"
    require(reference_path.is_file() and file_sha(reference_path) == PLANS_SHA256,
            "Archived plans source missing or changed")
    require(json_hash(plans) == json_hash(read_json(reference_path)),
            "CRPD requires the complete unchanged archived model plans, not current dataset plans")
    cfg = plans["configurations"]["3d_fullres"]
    require(cfg["batch_size"] == 1 and cfg["patch_size"] == [16, 512, 512], "Invalid scientific batch/patch")
    require(cfg.get("spatial_preprocessing") is None
            and cfg.get("spacing_is_case_specific") is not True,
            "Model asset must remain unchanged; it is topology-only, not the V6 data geometry")
    require(cfg["UNet_class_name"] == "PlainConvUNet" and cfg["UNet_base_num_features"] == 64
            and cfg["unet_max_num_features"] == 512, "Invalid archived architecture")
    return True


def geometry_contract():
    """Separate immutable model topology from the actual Dataset498 geometry."""
    path = PACKAGE / "assets" / "dataset498_data_plans.json"
    require(path.is_file() and file_sha(path) == DATA_PLANS_SHA256,
            "Dataset498 data-plan asset is missing or changed")
    cfg = read_json(path)["configurations"]["3d_fullres"]
    require(cfg.get("spatial_preprocessing") == SPATIAL_POLICY
            and cfg.get("spacing_is_case_specific") is True
            and cfg.get("use_mask_for_norm") == [False] * 3
            and cfg.get("normalization_schemes") == ["ZScoreNormalization"] * 3,
            "Dataset498 must declare case-specific full-FOV geometry")
    return {"schema": GEOMETRY_SCHEMA, "policy": SPATIAL_POLICY,
            "model_plans_sha256": PLANS_SHA256,
            "prepared_data_plans_sha256": DATA_PLANS_SHA256,
            "shape_policy": "preserve_depth_resize_inplane_512",
            "spacing_policy": "per_case_original_spacing_times_shape_over_prepared_shape",
            "patch_size": [16, 512, 512], "batch_size": 1}


def validate_data_geometry_root(root):
    path = Path(root) / "nnUNetPlans.json"
    require(path.is_file() and file_sha(path) == DATA_PLANS_SHA256,
            "Prepared-data Plans differ from the approved Dataset498 release")
    return geometry_contract()


def _token(value, name):
    require(isinstance(value, str) and bool(re.fullmatch(r"[!-~]+", value)) and "|" not in value,
            f"{name} must be nonempty canonical case-sensitive ASCII without whitespace or '|'")
    return value


def group_digest(group_token, namespace):
    _token(group_token, "group_token")
    return hashlib.sha256(
        f"CRPD-rescuecue-pretrained-12k-full3c-v1|{ROLE_SEED}|{namespace}|{group_token}".encode("utf-8")
    ).hexdigest()


def assign_roles(cases):
    require(isinstance(cases, list) and cases, "Explicit nonempty case manifest required")
    seen, groups = set(), {}
    for case in cases:
        token = _token(case.get("case_token"), "case_token")
        group = _token(case.get("group_token"), "group_token")
        require(token not in seen, "Duplicate case_token")
        seen.add(token)
        require(case.get("split") in ("U", "V", "T"), "Every case requires explicit U/V/T split")
        require(bool(case.get("identity_provenance")), "Identity provenance is required; do not infer patient identity")
        record = groups.setdefault(group, {"split": case["split"], "cases": []})
        require(record["split"] == case["split"], "A group crosses U/V/T boundaries")
        record["cases"].append(token)
    training_groups = sorted(g for g in groups if groups[g]["split"] == "U")
    require(training_groups, "At least one explicitly assigned U training group is required")
    training_cases = sorted(t for g in training_groups for t in groups[g]["cases"])
    names = ("mining_fit", "projector_fit", "student_fit")
    role = {name: list(training_cases) for name in names}
    role["groups"] = {name: list(training_groups) for name in names}
    role["digests"] = {g: group_digest(g, "U") for g in training_groups}
    role["counts"] = {name: {"groups": len(training_groups), "examinations": len(training_cases)} for name in names}
    validation = sorted(g for g in groups if groups[g]["split"] == "V")
    role["groups"]["monitor"] = validation
    role["monitor"] = sorted(t for g in validation for t in groups[g]["cases"])
    role["counts"]["monitor"] = {"groups": len(validation), "examinations": len(role["monitor"])}
    return {"0": role}


def require_frozen_case_roles(cases, split):
    """Reject source or prepared U/V relabels; never derive a new split."""
    require(isinstance(split, list) and split and isinstance(split[0], dict)
            and set(split[0]) >= {"train", "val"}, "Approved split is malformed")
    require(isinstance(cases, list) and all(isinstance(case, dict)
            and isinstance(case.get("case_token"), str) for case in cases),
            "Prepared cases require string case tokens")
    train, val = split[0]["train"], split[0]["val"]
    require(isinstance(train, list) and isinstance(val, list)
            and all(isinstance(token, str) for token in train + val),
            "Approved split requires string train/val tokens")
    train_tokens, val_tokens = set(train), set(val)
    require(not train_tokens & val_tokens and
            {case.get("case_token") for case in cases} == train_tokens | val_tokens
            and len(cases) == len(train_tokens) + len(val_tokens)
            and len(train) == len(train_tokens) and len(val) == len(val_tokens),
            "Prepared roster differs from approved split")
    for case in cases:
        token = case.get("case_token")
        require(case.get("split") == ("U" if token in train_tokens else "V"),
                "Prepared case U/V role differs from approved Dataset498 fold")


def validate_prepared_case_geometry(case, dataset_root):
    """Revalidate small geometry sidecars, not image data, at release admission."""
    from .case_geometry import validate_case_geometry
    source = case.get("source_cache_properties")
    props = case.get("outputs", {}).get("properties")
    for entry, name in ((source, "source PKL"), (props, "prepared properties")):
        require(isinstance(entry, dict) and {"path", "bytes", "sha256"} <= set(entry),
                name + " binding missing")
        path = Path(entry["path"])
        require(path.is_file() and path.stat().st_size == entry["bytes"]
                and file_sha(path) == entry["sha256"], name + " changed")
    require(Path(source["path"]).resolve().is_relative_to(Path(dataset_root).resolve()),
            "Source properties escaped Dataset498 root")
    properties = read_json(props["path"])
    require(properties.get("source_cache_properties") == source, "Source properties binding differs")
    data_plans = read_json(PACKAGE / "assets" / "dataset498_data_plans.json")
    geometry = validate_case_geometry(properties.get("nnunet"), data_plans,
        properties.get("native_shape_zyx"), properties.get("nnunet", {}).get("spacing"))
    declared = case.get("geometry", {})
    require(declared.get("case_geometry_sha256") == json_hash(geometry)
            and declared.get("shape") == geometry["shape_after_resampling"]
            and declared.get("effective_spacing") == geometry["spacing_after_resampling"],
            "Prepared case geometry identity differs")
    return geometry


def require_study_identity(manifest):
    """Require audited patient groups in both source and prepared study manifests."""
    scope = DATA_POLICY["identity_scope"]
    require(manifest.get("identity_scope") == scope, f"Study requires identity_scope {scope}")
    cases = manifest.get("cases")
    require(isinstance(cases, list) and cases and all(
        isinstance(case, dict) and isinstance(case.get("identity_provenance"), dict)
        and case["identity_provenance"].get("identity_scope") == scope for case in cases),
        "Every study case requires verified patient provenance")
    audit = manifest.get("cohort_identity_audit")
    require(isinstance(audit, dict) and audit.get("status") == "PASS"
            and isinstance(audit.get("artifact"), dict),
            "Verified-patient scope requires a PASS cohort_identity_audit with an artifact")
    return audit["artifact"]


def _study_inputs(manifest):
    from .modality_layout import PHYSICAL_CHANNEL_NAMES
    require(manifest.get("data_policy") == DATA_POLICY, "Single-rotation data policy changed")
    artifact = require_study_identity(manifest)
    path = Path(str(artifact.get("path", "")))
    require(path.is_file() and path.stat().st_size == artifact.get("bytes")
            and file_sha(path) == artifact.get("sha256"), "Verified identity audit artifact changed")
    from .student_preprocessing_gate import validate_student_preprocessing_qc
    root = manifest.get("dataset498_root")
    require(isinstance(root, str) and bool(root), "Dataset498 3C release path missing")
    validate_data_geometry_root(root)
    split_path = Path(root) / "splits_final.json"
    require(file_sha(split_path) == APPROVED_SPLIT_SHA256
            and manifest.get("split_sha256") == APPROVED_SPLIT_SHA256,
            "Prepared manifest is not bound to the approved Dataset498 fold")
    require(read_json(Path(root) / "dataset.json").get("channel_names") == PHYSICAL_CHANNEL_NAMES,
            "Prepared manifest source no longer declares physical [T1,T2,T1c]")
    require(manifest.get("student_preprocessing_qc") == validate_student_preprocessing_qc(root),
            "Dataset498 Student T1/T2-only raw-replay QC changed")
    full = manifest.get("full_teacher_preprocessing")
    require(isinstance(full, dict) and set(full) >= {"plans", "dataset", "dataset_json", "preprocessing"}
            and full.get("dataset_json", {}).get("channel_names") == PHYSICAL_CHANNEL_NAMES
            and full.get("role") == "dataset498_prepared_data_geometry_only_not_teacher_network"
            and full.get("model_plans_sha256") == PLANS_SHA256
            and full.get("prepared_data_plans_sha256") == DATA_PLANS_SHA256
            and manifest.get("full_teacher_preprocessing_sha256") == json_hash(full["preprocessing"]),
            "Prepared manifest lacks its Full-3C preprocessing binding")
    return root, read_json(split_path)


def validate_manifest(manifest, formal=False):
    from .modality_layout import layout_binding

    local = manifest.get("schema") == LOCAL_MANIFEST
    require(local or manifest.get("schema") == "crpd-rescuecue-dataset498-combined3-prepared-v6-geometryA",
            "Unknown RescueCue prepared manifest")
    require(manifest.get("plans_sha256") == PLANS_SHA256, "Prepared manifest uses different model plans")
    require(manifest.get("geometry_contract") == geometry_contract(), "Prepared geometry contract differs")
    require(manifest.get("layout_binding") == layout_binding(), "Prepared physical channel layout differs")
    if local:
        from .local import verify_split
        root, split = manifest.get("prepared_root"), verify_split(manifest)
    else:
        root, split = _study_inputs(manifest)
    prepared_root = manifest.get("prepared_root")
    require(isinstance(prepared_root, str) and bool(prepared_root),
            "Versioned CRPD prepared root is required")
    admission_path = Path(prepared_root) / "combined3_file_admission.json"
    require(admission_path.is_file(), "Offline full-file admission is missing")
    admission = read_json(admission_path)
    schema = "rescuecue-local-admission-v1" if local else "rescuecue-dataset498-combined3-file-admission-v6-geometryA"
    require(admission.get("schema") == schema
            and admission.get("status") == "PASS"
            and admission.get("manifest_sha256") == json_hash(manifest)
            and admission.get("student_preprocessing_qc") == manifest["student_preprocessing_qc"],
            "Combined3 offline admission differs from prepared manifest/QC")
    cases = manifest.get("cases")
    require(isinstance(cases, list) and set(admission.get("cases", {})) ==
            {case.get("case_token") for case in cases},
            "Combined3 admission case roster differs")
    require_frozen_case_roles(cases, split)
    for case in cases:
        validate_prepared_case_geometry(case, root)
        data_entry = case.get("outputs", {}).get("data", {})
        require(data_entry.get("format") == "combined3-nnunet-v5"
                and data_entry.get("channels") == ["T1", "T2", "T1c"]
                and data_entry.get("layout_binding") == layout_binding(),
                "Every prepared image must be one Dataset498 combined3 mmap")
        expected = {key: data_entry.get(key) for key in ("path", "sha256", "bytes", "fingerprint")}
        require(admission["cases"].get(case["case_token"]) == expected,
                "Combined3 case admission differs")
        path = Path(str(data_entry["path"]))
        require(path.is_file() and path.resolve().is_relative_to(Path(root).resolve()),
                "Combined3 source escaped the QC-bound Dataset498 release")
        stat = path.stat()
        fingerprint = {"bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
                       "ctime_ns": int(stat.st_ctime_ns), "dev": int(stat.st_dev),
                       "ino": int(stat.st_ino)}
        require(fingerprint == data_entry.get("fingerprint"),
                "Combined3 source changed after offline full-file admission")
    if formal and not local:
        receipt = read_json(Path(root) / "NYCU_STUDENT_PREPROCESSING_AUDIT.json")
        report = read_json(Path(root) / receipt["report"])
        require(not receipt.get("synthetic_test_fixture") and not report.get("synthetic_test_fixture"),
                "Synthetic preprocessing QC cannot admit formal training")
    expected = assign_roles(manifest.get("cases"))
    require(manifest.get("roles") == expected, "Single-rotation fitting roles/digests changed")
    if formal:
        require(not manifest.get("diagnostic", False) and manifest.get("diagnostic_patch_size") is None, "Diagnostic data cannot be promoted to a formal run")
    return manifest


def require_artifact_sources(stored, path, kind):
    """This distribution accepts only artifacts produced by the same code."""
    require(stored == source_hashes(), f"{kind} source mismatch; rebuild with this release")


def nnunet_root():
    import nnunetv2
    return Path(nnunetv2.__file__).resolve().parent


def source_hashes():
    """Bind local code and upstream components used by this release."""
    sources = {p.relative_to(PACKAGE).as_posix(): file_sha(p) for p in sorted(PACKAGE.rglob("*.py"))}
    for relative in ("training/nnUNetTrainer/nnUNetTrainer.py",
                     "preprocessing/preprocessors/default_preprocessor.py",
                     "preprocessing/cropping/cropping.py",
                     "preprocessing/normalization/default_normalization_schemes.py",
                     "utilities/plans_handling/plans_handler.py",
                     "utilities/get_network_from_plans.py",
                     "inference/sliding_window_prediction.py"):
        sources["nnunetv2/" + relative] = file_sha(nnunet_root() / relative)
    return sources


def runtime_fingerprint():
    import importlib.metadata
    import torch
    versions = {}
    for distribution in ("nnunetv2", "numpy", "scipy", "dynamic-network-architectures", "batchgenerators", "batchgeneratorsv2", "SimpleITK"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "unavailable"
    devices = [{"index": index, "name": torch.cuda.get_device_name(index),
                "total_memory": torch.cuda.get_device_properties(index).total_memory}
               for index in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    return {"python": platform.python_version(), "torch": str(torch.__version__), "gpu_devices": devices,
            "cuda_build": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "versions": versions, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def load_config(path):
    path = Path(path).resolve()
    config = copy.deepcopy(read_json(path))
    require(config.get("schema") in (LOCAL_CONFIG, STUDY_CONFIG), "Unknown RescueCue configuration")
    if config["schema"] == LOCAL_CONFIG:
        allowed = {"schema", "template", "raw_root", "splits_csv", "output_root", "teacher_sources", "runtime"}
        require(set(config) <= allowed, "Unexpected local configuration keys")
        require(all(isinstance(config.get(k), str) and config[k].strip()
                    for k in ("raw_root", "splits_csv", "output_root")), "Missing local dataset paths")
        teachers = config.get("teacher_sources")
        require(isinstance(teachers, dict) and set(teachers) == {"full", "shared"}
                and all(isinstance(v, str) and v.strip() for v in teachers.values()),
                "Both Teacher paths are required")
    require(not config.get("template", False), "Fill and copy the configuration template before execution")
    for name in ("raw_root", "splits_csv", "output_root", "source_manifest", "manifest", "teacher_root", "full_teacher_source", "dataset498_root", "mining_bank",
                 "full_checkpoint", "shared_checkpoint", "projector_checkpoint", "student_checkpoint"):
        if config.get(name):
            candidate = Path(config[name])
            config[name] = str(candidate if candidate.is_absolute() else (path.parent / candidate).resolve())
    for name in ("resident_shared_checkpoints", "resident_projector_checkpoints"):
        if name in config:
            require(isinstance(config[name], list), f"{name} must be a list")
            config[name] = [str(Path(value) if Path(value).is_absolute() else (path.parent / value).resolve())
                            for value in config[name]]
    for name in ("teacher_sources", "teacher_ready_receipts"):
        if name in config:
            require(isinstance(config[name], dict) and set(config[name]) <= {"full", "shared"},
                    f"{name} must map only full/shared Teachers")
            config[name] = {view: str(Path(value) if Path(value).is_absolute()
                                      else (path.parent / value).resolve())
                            for view, value in config[name].items()}
    runtime = config.get("runtime", {})
    if runtime.get("equivalence_profile"):
        candidate = Path(runtime["equivalence_profile"])
        runtime["equivalence_profile"] = str(candidate if candidate.is_absolute() else (path.parent / candidate).resolve())
    require(bool(config.get("output_root")), "output_root is required")
    for name in ("equivalence_profile", "residency_profile"):
        value = config.get("runtime", {}).get(name)
        if value:
            candidate = Path(value)
            config["runtime"][name] = str(candidate if candidate.is_absolute() else (path.parent / candidate).resolve())
    supplied = config.get("recipe", {})
    require(all(k in RECIPE and supplied[k] == RECIPE[k] for k in supplied), "Scientific recipe override is not CRPD single v1")
    policy = local_policy(file_sha(config["splits_csv"])) if config["schema"] == LOCAL_CONFIG else DATA_POLICY
    config["recipe"] = copy.deepcopy(recipe_for(policy))
    config["method"] = method_config(config)
    return config
