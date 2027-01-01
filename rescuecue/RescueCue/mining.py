"""Immutable Full/Shared native rescue and hard-background mining bank."""
from __future__ import annotations

import copy
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .contract import (CUE_POLICY, LOCAL_MANIFEST, MATCHING_POLICY, PLANS_SHA256,
                       check_config_binding, recipe_for, validate_policy,
                       TEACHER_MINING_INFERENCE,
                       atomic_json, file_sha, json_hash, load_config, read_json,
                       require, source_hashes, validate_manifest, geometry_contract)
from .matching import matching_hash, mine_case
from . import lossless_arrays


BANK_SCHEMA = "crpd-rescuecue-dataset498-combined3-mining-bank-v6-geometryA"


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": file_sha(path), "bytes": int(path.stat().st_size)}


def _save_array(path: Path, array: np.ndarray) -> dict[str, Any]:
    if np.asarray(array).dtype.kind in ("b", "u"):
        return lossless_arrays.save(path, array)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            np.save(stream, np.ascontiguousarray(array), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return _artifact(path)


def _load_artifact(entry: Mapping[str, Any], name: str, *, mmap: bool = True) -> np.ndarray:
    if entry.get("format") == lossless_arrays.FORMAT:
        return lossless_arrays.load(entry)
    require(isinstance(entry, Mapping) and {"path", "sha256", "bytes"} <= set(entry),
            f"{name} lacks immutable path/hash/size binding")
    path = Path(str(entry["path"])).resolve()
    require(path.is_file() and path.stat().st_size == int(entry["bytes"]), f"{name} is missing or changed size")
    require(file_sha(path) == str(entry["sha256"]), f"{name} hash changed")
    return np.asarray(np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False))


def _load_json_artifact(entry: Mapping[str, Any], name: str) -> dict[str, Any]:
    require(isinstance(entry, Mapping) and {"path", "sha256", "bytes"} <= set(entry),
            f"{name} lacks immutable path/hash/size binding")
    path = Path(str(entry["path"])).resolve()
    require(path.is_file() and path.stat().st_size == int(entry["bytes"]), f"{name} is missing or changed size")
    require(file_sha(path) == str(entry["sha256"]), f"{name} hash changed")
    return read_json(path)


def _load_native_gt(case: Mapping[str, Any]) -> np.ndarray:
    entry = case.get("source", {}).get("gt")
    require(isinstance(entry, Mapping) and {"path", "sha256", "bytes"} <= set(entry),
            "Prepared case lacks immutable native GT binding")
    path = Path(str(entry["path"])).resolve()
    require(path.is_file() and path.stat().st_size == int(entry["bytes"]) and file_sha(path) == entry["sha256"],
            "Native GT source changed")
    import SimpleITK as sitk
    array = np.asarray(sitk.GetArrayFromImage(sitk.ReadImage(str(path))))
    require(array.ndim == 3 and np.isfinite(array).all(), "Native GT is not a finite 3-D image")
    return array


def _configuration(value: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    return load_config(value)


def _prepared_manifest(config: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(config.get("manifest", Path(str(config["output_root"])) / "manifest.json"))).resolve()
    require(path.is_file(), f"Prepared manifest is missing: {path}")
    from .data import _load_manifest
    manifest = _load_manifest(path)
    check_config_binding(config, manifest)
    return manifest


def _teacher_origin(local):
    return "local_declared_training_roster" if local else "dataset498_v6_geometryA_same_roster_teacher_by_view"


def _teacher_pair(config, manifest, diagnostic):
    from .training import _component_checkpoint, _validate_weights, capture_rng, restore_rng
    from .networks import build_network, freeze
    local = manifest["schema"] == LOCAL_MANIFEST
    states, bindings, networks = {}, {}, {}
    saved = capture_rng()
    try:
        for view in ("full", "shared"):
            state, binding = _component_checkpoint(config, manifest, 0, view, diagnostic)
            receipt = state["external_provenance"]
            require(receipt["view"] == view and receipt["original_tensor_equality_verified"] is True,
                    "Mining requires the verified external Teacher pair")
            network = build_network(state["plans"], device="cpu", deep_supervision=False, view=view)
            _validate_weights(network, state["network_weights"])
            network.load_state_dict(state["network_weights"], strict=True)
            states[view], networks[view] = state, freeze(network)
            bindings[view] = dict(binding, origin=_teacher_origin(local),
                original_sha256=receipt["selected_checkpoint"]["sha256"],
                weights_sha256=receipt["sources"]["teacher_weights"]["sha256"],
                initialization_verified=False, current_roster_verified=not local)
    finally:
        restore_rng(saved)
    return states, bindings, networks


def _probability(network, data: np.ndarray, indices: Sequence[int], patch_size: Sequence[int],
                 device: str, properties: Mapping[str, Any], plans: Mapping[str, Any]) -> np.ndarray:
    import torch
    from .inference import _native_probability, predict_array
    from .case_geometry import validate_case_geometry
    from .inference import _source_data_plans

    network = network.to(torch.device(device))
    try:
        logits = predict_array(network, np.asarray(data[list(indices)], dtype=np.float32),
                               tuple(map(int, patch_size)), device=device,
                               mirror_axes=tuple(TEACHER_MINING_INFERENCE["mirror_axes"]))
        probability = torch.softmax(logits.float(), dim=0)[1]
        geometry = validate_case_geometry(properties["nnunet"], _source_data_plans())
        native_gt = properties["raw_geometry"]["gt"]
        native = _native_probability(probability, geometry,
            reference_shape_zyx=tuple(reversed(native_gt["size_xyz"])),
            reference_spacing_zyx=tuple(reversed(native_gt["spacing_xyz"])))
        require(native.ndim == 3 and np.isfinite(native).all() and native.dtype == np.float32,
                "Teacher native probability is invalid")
        return native
    finally:
        network.to(torch.device("cpu"))


def _combined3_teacher_probabilities(entry, data, networks, patch_size, device, properties, states):
    """Mining sees the physical file order, not the crop stream's logical view."""
    from .modality_layout import layout_binding
    require(entry.get("format") == "combined3-nnunet-v5"
            and entry.get("channels") == ["T1", "T2", "T1c"]
            and entry.get("layout_binding") == layout_binding(),
            "Mining requires the admitted physical Dataset498 T1/T2/T1c cache")
    full = _probability(networks["full"], data, (0, 2, 1), patch_size, device,
                        properties, states["full"]["plans"])
    shared = _probability(networks["shared"], data, (0, 1), patch_size, device,
                          properties, states["shared"]["plans"])
    return full, shared


def mine(config: Mapping[str, Any] | str | Path, device: str = "cuda",
         diagnostic: bool = False, max_cases: int | None = None) -> dict[str, Any]:
    """Run both frozen Teachers and write ``mining_bank.json``.

    ``max_cases`` is diagnostic-only and deliberately creates a partial bank
    that formal loading rejects.
    """
    cfg = _configuration(config)
    require(bool(cfg.get("output_root")), "output_root is required")
    manifest = _prepared_manifest(cfg)
    local = manifest["schema"] == LOCAL_MANIFEST
    require(bool(diagnostic) == bool(manifest.get("diagnostic", False)),
            "Mining diagnostic status must match the prepared manifest")
    require(max_cases is None or (diagnostic and isinstance(max_cases, int) and max_cases > 0),
            "max_cases is allowed only as a positive diagnostic limit")
    output_path = Path(str(cfg.get("mining_bank", Path(str(cfg["output_root"])) / "mining_bank.json"))).resolve()
    states, teacher_bindings, networks = _teacher_pair(cfg, manifest, diagnostic)
    expected_teacher_hashes = {k: v["sha256"] for k, v in teacher_bindings.items()}
    if output_path.exists():
        return load_mining_bank(output_path, manifest=manifest,
                                expected_teacher_hashes=expected_teacher_hashes,
                                formal=not diagnostic)
    fitting = list(manifest["roles"]["0"]["mining_fit"])
    selected_tokens = fitting if max_cases is None else fitting[:max_cases]
    case_index = {str(case["case_token"]): case for case in manifest["cases"]}
    require(all(token in case_index for token in selected_tokens), "Mining case is missing from manifest")
    patch_size = tuple(map(int, manifest.get("diagnostic_patch_size") or manifest["patch_size"]))
    bank_root = output_path.parent / "mining_native"
    progress_path = output_path.with_name(output_path.stem + ".partial" + output_path.suffix)

    def bank_payload(current_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        current_tokens = [str(row["case_token"]) for row in current_rows]
        partial = current_tokens != fitting
        return {"schema": BANK_SCHEMA, "complete": not partial, "partial": partial,
                "diagnostic": bool(diagnostic), "plans_sha256": PLANS_SHA256,
                "geometry_contract": geometry_contract(),
                "data_policy": copy.deepcopy(manifest["data_policy"]), "manifest_sha256": json_hash(manifest),
                "source_manifest": copy.deepcopy(manifest.get("source_manifest")),
                "recipe_sha256": json_hash(recipe_for(manifest["data_policy"])),
                "teacher_mining_inference": copy.deepcopy(TEACHER_MINING_INFERENCE),
                "teacher_mining_inference_sha256": json_hash(TEACHER_MINING_INFERENCE),
                "matching_policy": copy.deepcopy(MATCHING_POLICY), "matching_sha256": matching_hash(),
                "cue_policy": copy.deepcopy(CUE_POLICY), "cue_sha256": json_hash(CUE_POLICY),
                "source_hashes": source_hashes(), "teacher_bindings": teacher_bindings,
                "teacher_initialization_matched": False, "current_teacher_roster_verified": not local,
                "case_tokens": current_tokens, "cases": list(current_rows)}

    import datetime, time
    started = time.monotonic()
    telemetry_path = output_path.parent / "mining_status.json"
    def telemetry(completed, phase):
        atomic_json(telemetry_path, dict(phase=phase, completed_cases=completed,
            total_cases=len(fitting), resumed_cases=resumed_cases, elapsed_seconds=time.monotonic()-started,
            updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    rows = []
    resumed_cases = 0
    if progress_path.exists():
        progress = load_mining_bank(progress_path, manifest=manifest,
                                    expected_teacher_hashes=expected_teacher_hashes, formal=False)
        require(bool(progress.get("diagnostic")) == bool(diagnostic),
                "Partial mining bank diagnostic status changed")
        progress_tokens = list(progress["case_tokens"])
        require(progress_tokens == selected_tokens[:len(progress_tokens)],
                "Partial mining bank is not a prefix of the requested case roster")
        rows = copy.deepcopy(progress["cases"])
    resumed_cases = len(rows)
    telemetry(len(rows), "running")
    for token in selected_tokens[len(rows):]:
        case = case_index[token]
        data = _load_artifact(case["outputs"]["data"], f"{token}.data", mmap=False)
        require(data.dtype == np.float32 and data.ndim == 4 and data.shape[0] == 3 and np.isfinite(data).all(),
                "Prepared mining data must be finite float32 [3,D,H,W], physical ordered T1/T2/T1c")
        properties = _load_json_artifact(case["outputs"]["properties"], f"{token}.properties")
        full_probability, shared_probability = _combined3_teacher_probabilities(
            case["outputs"]["data"], data, networks, patch_size, device, properties, states)
        gt = _load_native_gt(case)
        require(gt.shape == full_probability.shape == shared_probability.shape,
                "Native GT/Teacher probability shapes differ")
        spacing = tuple(reversed(tuple(float(v) for v in properties["raw_geometry"]["gt"]["spacing_xyz"])))
        mined = mine_case(gt, full_probability, shared_probability, spacing)
        from .data import map_native_sidecar
        prepared_hard_ids, mapping_report = map_native_sidecar(case, mined["hard_native_ids"])
        require(prepared_hard_ids.dtype == np.uint32 and prepared_hard_ids.shape == tuple(case["geometry"]["shape"]),
                "Mapped hard IDs differ from the prepared uint32 grid")
        root = bank_root / ("case_" + __import__("hashlib").sha256(token.encode("ascii")).hexdigest()[:24])
        outputs = {"hard_ids": _save_array(root / "hard_ids.npy", prepared_hard_ids)}
        native = {
            "gt_ids": _save_array(root / "gt_ids.npy", mined["gt_ids"].astype(np.uint32, copy=False)),
            "full_probability": _save_array(root / "full_probability.npy", full_probability),
            "shared_probability": _save_array(root / "shared_probability.npy", shared_probability),
            "full_prediction_ids": _save_array(root / "full_prediction_ids.npy", mined["full_prediction_ids"].astype(np.uint32, copy=False)),
            "shared_prediction_ids": _save_array(root / "shared_prediction_ids.npy", mined["shared_prediction_ids"].astype(np.uint32, copy=False)),
            "hard_ids": _save_array(root / "hard_native_ids.npy", mined["hard_native_ids"].astype(np.uint32, copy=False)),
        }
        rows.append({"case_token": token, "rescue_native_ids": list(mined["rescue_native_ids"]),
                     "outputs": outputs, "native": native, "native_to_prepared": mapping_report,
                     "spacing_zyx": list(spacing),
                     "case_geometry_sha256": json_hash(properties),
                     "case_geometry_artifact": copy.deepcopy(case["outputs"]["properties"]),
                     "counts": {"rescue": len(mined["rescue_native_ids"]),
                                "hard_native": int(mined["hard_native_ids"].max(initial=0)),
                                "hard_prepared": int(prepared_hard_ids.max(initial=0)),
                                "full_unmatched": len(mined["full"]["unmatched_prediction_ids"]),
                                "shared_unmatched": len(mined["shared"]["unmatched_prediction_ids"])}})
        atomic_json(progress_path, bank_payload(rows))
        telemetry(len(rows), "running")
        print(f"RescueCue mining: {len(rows)}/{len(fitting)} cases", flush=True)
    bank = bank_payload(rows)
    require(bank["case_tokens"] == selected_tokens, "Mining did not finish its requested case roster")
    atomic_json(progress_path, bank)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(progress_path, output_path)
    telemetry(len(rows), "complete")
    return load_mining_bank(output_path, manifest=manifest,
                            expected_teacher_hashes=expected_teacher_hashes,
                            formal=not diagnostic)


def load_mining_bank(bank_or_path: Mapping[str, Any] | str | Path, *,
                     manifest: Mapping[str, Any] | None = None,
                     expected_teacher_hashes: Mapping[str, str] | None = None,
                     formal: bool = True) -> dict[str, Any]:
    """Load and fully validate an immutable mining bank."""
    binding = None
    if isinstance(bank_or_path, Mapping):
        require(not formal, "Formal mining bank must be loaded from an immutable file path")
        bank = copy.deepcopy(dict(bank_or_path))
        binding = bank.pop("_binding", None)
    else:
        path = Path(bank_or_path).resolve()
        require(path.is_file(), f"Mining bank is missing: {path}")
        binding = {"path": str(path), "sha256": file_sha(path)}
        bank = read_json(path)
    require(bank.get("schema") == BANK_SCHEMA, f"Expected {BANK_SCHEMA}")
    policy = validate_policy(bank.get("data_policy"))
    local = "split_sha256" in policy
    if manifest is not None:
        require(policy == manifest["data_policy"], "Mining data policy differs from manifest")
    require(bank.get("plans_sha256") == PLANS_SHA256
            and bank.get("geometry_contract") == geometry_contract(),
            "Mining bank plans/data policy changed")
    require(bank.get("recipe_sha256") == json_hash(recipe_for(policy)), "Mining bank scientific recipe changed")
    require(bank.get("teacher_mining_inference") == TEACHER_MINING_INFERENCE
            and bank.get("teacher_mining_inference_sha256") == json_hash(TEACHER_MINING_INFERENCE),
            "Mining bank Teacher inference must be the exact TTA8 operator")
    source_manifest = bank.get("source_manifest")
    require(isinstance(source_manifest, Mapping) and {"path", "sha256", "bytes"} <= set(source_manifest),
            "Mining bank lacks source-manifest binding")
    source_path = Path(str(source_manifest["path"])).resolve()
    require(source_path.is_file() and source_path.stat().st_size == int(source_manifest["bytes"])
            and file_sha(source_path) == source_manifest["sha256"],
            "Mining bank source manifest is missing or changed")
    require(bank.get("matching_policy") == MATCHING_POLICY and bank.get("matching_sha256") == matching_hash(),
            "Mining matching policy/hash changed")
    require(bank.get("cue_policy") == CUE_POLICY and bank.get("cue_sha256") == json_hash(CUE_POLICY),
            "Mining cue policy/hash changed")
    from .contract import require_artifact_sources
    source_migration = require_artifact_sources(bank.get("source_hashes"), binding["path"] if binding else None, "mining_bank")
    if formal:
        require(bank.get("complete") is True and bank.get("partial") is False
                and bank.get("diagnostic") is False, "Formal mining rejects diagnostic, incomplete, or partial banks")
    teachers = bank.get("teacher_bindings")
    require(isinstance(teachers, Mapping) and set(teachers) == {"full", "shared"},
            "Mining bank requires exactly Full and Shared Teacher bindings")
    require(bank.get("teacher_initialization_matched") is False
            and bank.get("current_teacher_roster_verified") is (not local),
            "External Teacher provenance must remain explicit")
    for view in ("full", "shared"):
        record = teachers[view]
        require(isinstance(record, Mapping) and record.get("origin") == _teacher_origin(local)
                and record.get("initialization_verified") is False
                and record.get("current_roster_verified") is (not local),
                "External mining Teacher provenance changed")
        require(all(isinstance(record.get(key), str) and len(record[key]) == 64
                    for key in ("sha256", "original_sha256", "weights_sha256")),
                "External mining Teacher hash binding is incomplete")
        receipt_path = Path(record["path"])
        require(receipt_path.is_file() and file_sha(receipt_path) == record["sha256"],
                "External mining Teacher receipt changed")
        receipt = read_json(receipt_path)
        require(receipt.get("view") == view
                and receipt.get("selected_checkpoint", {}).get("sha256") == record["original_sha256"]
                and receipt["sources"]["teacher_weights"]["sha256"] == record["weights_sha256"],
                "External mining Teacher parent hashes disagree")
    if expected_teacher_hashes is not None:
        require(set(expected_teacher_hashes) == {"full", "shared"}
                and all(teachers[v]["sha256"] == expected_teacher_hashes[v] for v in ("full", "shared")),
                "Mining bank Teacher checkpoint hashes differ")
    rows = bank.get("cases")
    tokens = bank.get("case_tokens")
    require(isinstance(rows, list) and isinstance(tokens, list) and bool(tokens) and tokens == sorted(tokens)
            and [row.get("case_token") for row in rows] == tokens and len(tokens) == len(set(tokens)),
            "Mining cases/tokens are not unique and sorted")
    if manifest is not None:
        validate_manifest(manifest, formal=formal)
        require(bank.get("manifest_sha256") == json_hash(manifest), "Mining bank prepared-manifest binding changed")
        require(bank.get("source_manifest") == manifest.get("source_manifest"),
                "Mining bank source-manifest binding changed")
        expected = list(manifest["roles"]["0"]["mining_fit"])
        require(tokens == expected if formal else set(tokens) <= set(expected),
                "Mining cases differ from current U roster")
        manifest_cases = {str(case["case_token"]): case for case in manifest["cases"]}
    else:
        manifest_cases = {}
    for row in rows:
        token = str(row["case_token"])
        rescue = row.get("rescue_native_ids")
        require(isinstance(rescue, list) and rescue == sorted(set(rescue))
                and all(type(value) is int and value > 0 for value in rescue),
                f"{token} rescue_native_ids are not sorted positive unique integers")
        hard = _load_artifact(row.get("outputs", {}).get("hard_ids", {}), f"{token}.hard_ids")
        require(hard.dtype == np.uint32 and hard.ndim == 3, f"{token} prepared hard IDs must be uint32 3-D")
        if token in manifest_cases:
            require(tuple(hard.shape) == tuple(manifest_cases[token]["geometry"]["shape"]),
                    f"{token} prepared hard-ID shape changed")
            require(all(value <= int(manifest_cases[token]["native_component_count"]) for value in rescue),
                    f"{token} rescue ID exceeds native GT component count")
        native = row.get("native", {})
        arrays = {name: _load_artifact(native.get(name, {}), f"{token}.native.{name}")
                  for name in ("gt_ids", "full_probability", "shared_probability",
                               "full_prediction_ids", "shared_prediction_ids", "hard_ids")}
        shapes = {tuple(array.shape) for array in arrays.values()}
        require(len(shapes) == 1 and next(iter(shapes), ()) and len(next(iter(shapes))) == 3,
                f"{token} native mining artifact shapes differ")
        require(all(arrays[name].dtype == np.uint32 for name in
                    ("gt_ids", "full_prediction_ids", "shared_prediction_ids", "hard_ids")),
                f"{token} native component artifacts must be uint32")
        require(all(arrays[name].dtype == np.float32 and np.isfinite(arrays[name]).all()
                    and float(arrays[name].min(initial=0)) >= 0 and float(arrays[name].max(initial=1)) <= 1
                    for name in ("full_probability", "shared_probability")),
                f"{token} native probabilities are invalid")
        report = row.get("native_to_prepared")
        require(isinstance(report, Mapping) and report.get("source_ids") == sorted(report.get("source_ids", []))
                and report.get("represented_ids") == sorted(report.get("represented_ids", []))
                and report.get("vanished_ids") == sorted(report.get("vanished_ids", [])),
                f"{token} native-to-prepared mapping report is invalid")
        source_ids = set(report["source_ids"]); represented = set(report["represented_ids"])
        vanished = set(report["vanished_ids"])
        require(represented.isdisjoint(vanished) and represented | vanished == source_ids
                and source_ids == set(map(int, np.unique(arrays["hard_ids"][arrays["hard_ids"] > 0])))
                and represented == set(map(int, np.unique(hard[hard > 0])))
                and report.get("source_shape") == list(arrays["hard_ids"].shape)
                and report.get("mapped_shape") == list(hard.shape),
                f"{token} native-to-prepared ID preservation report differs from artifacts")
        require(set(rescue) <= set(map(int, np.unique(arrays["gt_ids"][arrays["gt_ids"] > 0]))),
                f"{token} rescue IDs are absent from native GT")
        spacing = row.get("spacing_zyx")
        require(isinstance(spacing, list) and len(spacing) == 3
                and all(type(value) in (int, float) and np.isfinite(value) and value > 0 for value in spacing),
                f"{token} native spacing_zyx is invalid")
        case_properties = _load_json_artifact(row.get("case_geometry_artifact", {}), f"{token}.geometry")
        from .case_geometry import validate_case_geometry
        from .inference import _source_data_plans
        gt_geometry = case_properties["raw_geometry"]["gt"]
        case_geometry = validate_case_geometry(case_properties["nnunet"], _source_data_plans(),
            tuple(reversed(gt_geometry["size_xyz"])), tuple(reversed(gt_geometry["spacing_xyz"])))
        require(row.get("case_geometry_sha256") == json_hash(case_properties) and
                np.array_equal(spacing, list(reversed(gt_geometry["spacing_xyz"]))) and
                tuple(arrays["gt_ids"].shape) == tuple(reversed(gt_geometry["size_xyz"])) and
                tuple(hard.shape) == tuple(case_geometry["shape_after_resampling"]),
                f"{token} mining geometry/physical native spacing binding changed")
        if token in manifest_cases:
            require(row["case_geometry_artifact"] == manifest_cases[token]["outputs"]["properties"],
                    f"{token} mining properties differ from prepared manifest")
        from .matching import label_components
        require(np.array_equal(arrays["hard_ids"], label_components(arrays["hard_ids"] > 0)),
                f"{token} native hard IDs are not canonical 26-connected components")
        if np.any(arrays["gt_ids"] > 0) and np.any(arrays["hard_ids"] > 0):
            from scipy import ndimage
            distance = ndimage.distance_transform_edt(arrays["gt_ids"] == 0, sampling=spacing)
            require(bool(np.all(distance[arrays["hard_ids"] > 0] > MATCHING_POLICY["hard_background_distance_mm"])),
                    f"{token} hard background violates strict native GT distance safety")
    result = copy.deepcopy(bank)
    if source_migration is not None:
        result["_source_migration"] = source_migration
    if binding is not None:
        result["_binding"] = copy.deepcopy(binding)
    return result


def attach_mining_cases(manifest: Mapping[str, Any], bank: Mapping[str, Any],
                        case_tokens: Sequence[str]) -> list[dict[str, Any]]:
    """Return selected prepared cases augmented by immutable mining sidecars."""
    require(isinstance(bank.get("_binding"), Mapping), "Loaded mining bank lacks its file binding")
    requested = [str(token) for token in case_tokens]
    require(requested and len(requested) == len(set(requested)), "case_tokens must be nonempty and unique")
    prepared = {str(case["case_token"]): case for case in manifest.get("cases", [])}
    mined = {str(case["case_token"]): case for case in bank.get("cases", [])}
    require(all(token in prepared and token in mined for token in requested),
            "Requested stream case is absent from prepared data or mining bank")
    result = []
    for token in requested:
        case = copy.deepcopy(prepared[token])
        sidecar = mined[token]
        existing = case.setdefault("outputs", {}).get("hard_ids")
        require(existing is None or existing == sidecar["outputs"]["hard_ids"],
                f"{token} has a conflicting hard-ID sidecar")
        case["outputs"]["hard_ids"] = copy.deepcopy(sidecar["outputs"]["hard_ids"])
        case["rescue_native_ids"] = list(sidecar["rescue_native_ids"])
        case["mining_bank_binding"] = copy.deepcopy(bank["_binding"])
        result.append(case)
    return result


__all__ = ["BANK_SCHEMA", "attach_mining_cases", "load_mining_bank", "mine"]
