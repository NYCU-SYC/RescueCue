"""Admit the release Teacher bundles and the explicitly opt-in local path."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import torch

from . import contract
from .modality_layout import layout_binding

SCHEMA = "rescuecue-dataset498-combined3-teacher-import-v6-geometryA"
READY_SCHEMA = "rescuecue-dataset498-combined3-teacher-ready-v6-geometryA"
WEIGHTS_SCHEMA = "rescuecue-dataset498-combined3-teacher-weights-v6-geometryA"
LOCAL_RECEIPT_SCHEMA = "rescuecue-local-teacher-import-v1"
CHANNELS = {"full": ["T1", "T1c", "T2"], "shared": ["T1", "T2"]}


def _artifact(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    return {"path": str(path), "bytes": int(path.stat().st_size),
            "sha256": contract.file_sha(path)}


def _local_mode(config: Mapping[str, Any], manifest: Mapping[str, Any]) -> bool:
    """Return the opt-in mode, rejecting a mixed local/release invocation."""
    contract.check_config_binding(config, manifest)
    return manifest["schema"] == contract.LOCAL_MANIFEST


def _local_checkpoint(directory: Any, view: str) -> tuple[Path, Path, dict[str, Any]]:
    """Read the small provider sidecar; do not deserialize the checkpoint here."""
    contract.require(view in CHANNELS, "Unknown Teacher view")
    checkpoint = Path(str(directory))
    contract.require(checkpoint.is_absolute() and checkpoint.is_file(),
                     "Local teacher_sources entries must be absolute checkpoint files")
    checkpoint = checkpoint.resolve(strict=True)
    sidecar = Path(str(checkpoint) + ".json")
    contract.require(sidecar.is_file(), "Local Teacher checkpoint sidecar is missing")
    sidecar = sidecar.resolve(strict=True)
    metadata = contract.read_json(sidecar)
    contract.require(isinstance(metadata, Mapping)
                     and metadata.get("view") == view
                     and metadata.get("channels") == CHANNELS[view],
                     "Local Teacher sidecar view/channel order differs")
    contract.require(metadata.get("sha256") == contract.file_sha(checkpoint),
                     "Local Teacher checkpoint hash differs from its sidecar")
    contract.require(isinstance(metadata.get("source"), str)
                     and bool(metadata["source"].strip()),
                     "Local Teacher sidecar provenance is missing")
    ids = metadata.get("training_case_ids")
    contract.require(isinstance(ids, list) and ids and all(isinstance(value, str) and value for value in ids)
                     and len(ids) == len(set(ids)),
                     "Local Teacher sidecar roster is not a unique string list")
    return checkpoint, sidecar, dict(metadata)


def _local_weights(checkpoint: Path, view: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Safely load and strictly validate one local checkpoint against RescueCue."""
    # Importing the helpers lazily avoids an import cycle during training startup.
    from .networks import build_network, model_plans_for_view
    from .training import capture_rng, restore_rng

    try:
        loaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
    except Exception as exc:
        contract.require(False, f"Local Teacher checkpoint is not safe weights: {exc}")
    if isinstance(loaded, Mapping) and "network_weights" in loaded:
        contract.require(set(loaded) == {"network_weights"},
                         "Local Teacher wrapper must contain only network_weights")
        state = loaded["network_weights"]
    else:
        state = loaded
    contract.require(isinstance(state, Mapping) and bool(state)
                     and all(isinstance(name, str) and torch.is_tensor(value)
                             for name, value in state.items()),
                     "Local Teacher must be a pure state_dict or network_weights wrapper")
    state = dict(state)
    plans = model_plans_for_view(view)
    saved = capture_rng()
    try:
        network = build_network(plans, device="cpu", deep_supervision=False, view=view)
        expected = network.state_dict()
        contract.require(set(state) == set(expected), "Local Teacher parameter keys differ")
        for name, tensor in state.items():
            reference = expected[name]
            contract.require(not tensor.is_sparse and tensor.shape == reference.shape
                             and tensor.dtype == reference.dtype,
                             f"Local Teacher tensor schema differs: {name}")
            if tensor.is_floating_point() or tensor.is_complex():
                contract.require(bool(torch.isfinite(tensor).all()),
                                 f"Local Teacher tensor is non-finite: {name}")
        network.load_state_dict(state, strict=True)
        loaded_state = network.state_dict()
        equal = all(torch.equal(loaded_state[name], tensor) for name, tensor in state.items())
        contract.require(equal, "Local Teacher tensor equality verification failed")
    finally:
        restore_rng(saved)
    return state, plans


def _local_receipt(checkpoint: Path, sidecar: Path, metadata: Mapping[str, Any],
                   view: str, config: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    expected_ids = manifest["roles"]["0"]["student_fit"]
    contract.require(set(metadata["training_case_ids"]) == set(expected_ids),
                     "Local Teacher roster differs from manifest student_fit")
    contract.require(checkpoint == Path(config["teacher_sources"][view]).resolve(strict=True),
                     "Local Teacher checkpoint differs from configuration")
    weights = _artifact(checkpoint)
    contract.require(weights["sha256"] == metadata["sha256"], "Teacher changed during validation")
    sidecar_artifact = _artifact(sidecar)
    sources = {"teacher_weights": weights, "teacher_sidecar": sidecar_artifact}
    # Local mode deliberately binds the manifest policy, not the release constant.
    contract.require(isinstance(manifest.get("data_policy"), Mapping),
                     "Local manifest data_policy is missing")
    return {
        "schema": LOCAL_RECEIPT_SCHEMA,
        "view": view,
        "channels": list(CHANNELS[view]),
        "channel_order": list(CHANNELS[view]),
        "source": metadata["source"],
        "sidecar": sidecar_artifact,
        "sidecar_sha256": sidecar_artifact["sha256"],
        "checkpoint_sha256": weights["sha256"],
        "training_case_ids": list(metadata["training_case_ids"]),
        "roster_provenance": "provider_declared_sidecar_not_independent_history_proof",
        "case_roster_verified": False,
        "sources": sources,
        "selected_checkpoint": weights,
        "manifest_sha256": contract.json_hash(manifest),
        "data_policy": copy.deepcopy(manifest["data_policy"]),
        "adapter_source_hashes": contract.source_hashes(),
        "teacher_weights_frozen": True,
        "original_tensor_equality_verified": True,
        "geometry_contract": manifest.get("geometry_contract"),
        "layout_binding": manifest.get("layout_binding"),
    }


def _import_local_teacher(checkpoint_arg: Any, view: str, config: Mapping[str, Any],
                          manifest: Mapping[str, Any]) -> dict[str, Any]:
    checkpoint, sidecar, metadata = _local_checkpoint(checkpoint_arg, view)
    expected = manifest["roles"]["0"]["student_fit"]
    contract.require(set(metadata["training_case_ids"]) == set(expected),
                     "Local Teacher roster differs from manifest student_fit")
    # Registration must prove the actual network load, while later validation stays metadata-only.
    if not manifest.get("diagnostic"):
        training = metadata.get("training")
        contract.require(isinstance(training, dict) and training.get("steps") == contract.TOTAL_STEPS
                         and training.get("diagnostic") is False
                         and training.get("view") == view
                         and training.get("scheduler") == contract.TEACHER_SCHEDULER
                         and training.get("steps_per_epoch") == contract.STEPS_PER_EPOCH
                         and training.get("poly_power") == contract.RECIPE["poly_power"]
                         and training.get("sampling_seed") == (contract.STUDENT_SEED if view == "shared" else contract.ROLE_SEED)
                         and training.get("initialization_seed") == contract.initialization_seed(view)
                         and training.get("geometry_contract") == contract.geometry_contract(),
                         "A formal Teacher needs 125000 updates and matching training and preprocessing settings")
    _local_weights(checkpoint, view)
    receipt = _local_receipt(checkpoint, sidecar, metadata, view, config, manifest)
    output = Path(config["output_root"]) / "imported_teachers" / f"{view}.json"
    contract.require(not output.exists(), "Teacher import receipt already exists")
    contract.atomic_json(output, receipt)
    return {"path": str(output), "sha256": contract.file_sha(output)}


def _validate_local_import(path: Any, record: Mapping[str, Any], view: str,
                           config: Mapping[str, Any], manifest: Mapping[str, Any]):
    """Validate local lineage and all small artifacts without loading weights."""
    path = Path(path).resolve(strict=True)
    contract.require(isinstance(record, Mapping) and contract.file_sha(path) == record.get("sha256"),
                     "Teacher import receipt changed")
    receipt = contract.read_json(path)
    checkpoint, sidecar, metadata = _local_checkpoint(config["teacher_sources"][view], view)
    expected = _local_receipt(checkpoint, sidecar, metadata, view, config, manifest)
    contract.require(receipt == expected, "Local Teacher artifacts, roster, or sources changed")
    return receipt, {"path": str(path), "sha256": record["sha256"]}


def verified(entry: Mapping[str, Any]) -> Path:
    contract.require(isinstance(entry, Mapping) and {"path", "bytes", "sha256"} <= set(entry),
                     "Teacher artifact binding incomplete")
    path = Path(str(entry["path"])).resolve(strict=True)
    contract.require(_artifact(path) == dict(entry), "Teacher artifact changed")
    return path


def _bundle_file(directory: Path, relative: Any) -> Path:
    contract.require(isinstance(relative, str) and bool(relative)
                     and not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                     "Teacher bundle file path must be relative")
    path = (directory / relative).resolve(strict=True)
    contract.require(path.is_relative_to(directory) and path.is_file(),
                     "Teacher bundle file escaped its root")
    return path


def _validate_bundle(directory: Path, ready_path: Path, view: str,
                     manifest: Mapping[str, Any], diagnostic: bool):
    from .modality_layout import layout_binding
    contract.require(view in CHANNELS, "Unknown Teacher view")
    directory = directory.resolve(strict=True)
    ready_path = ready_path.resolve(strict=True)
    contract.require(ready_path.parent == directory, "READY receipt outside Teacher bundle")
    ready = contract.read_json(ready_path)
    contract.require(ready.get("geometry_contract") == contract.geometry_contract(),
                     "Teacher READY geometry differs or is historical")
    contract.require(ready.get("schema") == READY_SCHEMA and ready.get("status") == "READY"
                     and ready.get("view") == view and ready.get("channels") == CHANNELS[view]
                     and ready.get("layout_binding") == layout_binding(),
                     "Not a Dataset498 v6 geometryA Teacher READY receipt")
    contract.require(ready.get("dataset498_root") == manifest["dataset498_root"]
                     and ready.get("manifest_sha256") == contract.json_hash(manifest)
                     and ready.get("student_preprocessing_qc") == manifest["student_preprocessing_qc"]
                     and ready.get("split_sha256") == contract.file_sha(
                         Path(manifest["dataset498_root"]) / "splits_final.json"),
                     "Teacher was not fitted to the same Dataset498 release/split/QC")
    contract.require(ready.get("case_count") == len(manifest["cases"])
                     and ready.get("train_case_count") == len(manifest["roles"]["0"]["student_fit"]),
                     "Teacher roster differs from prepared manifest")
    contract.require(ready.get("case_roster_verified") is True
                     and ready.get("original_tensor_equality_verified") is True,
                     "Teacher export requires actual roster and original-weight equality proof")
    steps = ready.get("successful_updates")
    contract.require(type(steps) is int and 0 < steps <= contract.TOTAL_STEPS and (diagnostic or steps == contract.TOTAL_STEPS),
                     "A formal Teacher must complete 125000 updates")
    contract.require(isinstance(ready.get("producer_source_sha256"), str)
                     and len(ready["producer_source_sha256"]) == 64,
                     "Teacher producer source identity missing")
    if not diagnostic:
        contract.require(ready.get("diagnostic") is False and ready.get("completed") is True,
                         "Formal Teacher bundle must be complete and non-diagnostic")
    names = ready.get("files")
    contract.require(isinstance(names, dict) and set(names) ==
                     {"selected_checkpoint", "teacher_weights", "plans", "dataset"},
                     "Teacher bundle file roster differs")
    paths = {name: _bundle_file(directory, value) for name, value in names.items()}
    hashes = ready.get("sha256")
    contract.require(isinstance(hashes, dict) and set(hashes) == set(paths)
                     and all(contract.file_sha(path) == hashes[name]
                             for name, path in paths.items()),
                     "Teacher checkpoint/weights/sidecars changed")
    dataset = contract.read_json(paths["dataset"])
    plans = contract.read_json(paths["plans"])
    contract.require(dataset.get("channel_names") ==
                     {str(i): name for i, name in enumerate(CHANNELS[view])}
                     and dataset.get("labels") == {"background": 0, "tumor": 1},
                     "Teacher dataset sidecar differs")
    from .networks import build_network, validate_network_plans
    validate_network_plans(plans, view)
    weights = torch.load(paths["teacher_weights"], map_location="cpu", weights_only=True)
    contract.require(isinstance(weights, dict) and weights.get("geometry_contract") == contract.geometry_contract(),
                     "Teacher weights geometry differs or is historical")
    contract.require(isinstance(weights, dict) and weights.get("schema") == WEIGHTS_SCHEMA
                     and weights.get("view") == view
                     and weights.get("layout_binding") == layout_binding()
                     and weights.get("manifest_sha256") == contract.json_hash(manifest)
                     and weights.get("selected_checkpoint_sha256") == hashes["selected_checkpoint"],
                     "Teacher safe-weights provenance differs")
    from .training import _validate_weights, capture_rng, restore_rng
    rng = capture_rng()
    try:
        network = build_network(plans, device="cpu", deep_supervision=False, view=view)
        _validate_weights(network, weights.get("network_weights"))
    finally:
        restore_rng(rng)
    return ready, paths, hashes, plans, weights


def validate_source(state: Mapping[str, Any], view: str, plans: Mapping[str, Any],
                    dataset: Mapping[str, Any]):
    from .modality_layout import layout_binding
    contract.require(state.get("geometry_contract") == contract.geometry_contract(),
                     "Teacher source geometry differs")
    contract.require(state.get("schema") == WEIGHTS_SCHEMA and state.get("view") == view,
                     "Not Dataset498 v6 geometryA Teacher safe weights")
    contract.require(state.get("layout_binding") == layout_binding(),
                     "Teacher safe weights use a different physical layout")
    contract.require(dataset.get("channel_names") ==
                     {str(i): name for i, name in enumerate(CHANNELS[view])},
                     "Teacher channel order differs")
    return plans


def import_teacher(directory, view, config, manifest):
    if _local_mode(config, manifest):
        return _import_local_teacher(directory, view, config, manifest)
    directory = Path(directory).resolve(strict=True)
    ready_path = Path(config["teacher_ready_receipts"][view]).resolve(strict=True)
    ready, paths, hashes, plans, weights = _validate_bundle(
        directory, ready_path, view, manifest, bool(config.get("diagnostic", False)))
    receipt = {"schema": SCHEMA, "view": view, "ready": _artifact(ready_path),
               "layout_binding": layout_binding(),
               "sources": {name: _artifact(path) for name, path in paths.items()},
               "selected_checkpoint": _artifact(paths["selected_checkpoint"]),
               "manifest_sha256": contract.json_hash(manifest),
               "data_policy": contract.DATA_POLICY,
               "geometry_contract": contract.geometry_contract(),
               "adapter_source_hashes": contract.source_hashes(),
               "teacher_weights_frozen": True,
               "original_tensor_equality_verified": True,
               "successful_updates": ready["successful_updates"],
               "dataset498_root": manifest["dataset498_root"]}
    output = Path(config["output_root"]) / "imported_teachers" / f"{view}.json"
    contract.require(not output.exists(), "Teacher import receipt already exists")
    contract.atomic_json(output, receipt)
    return {"path": str(output), "sha256": contract.file_sha(output)}


def validate_import_binding(path, record, view, config, manifest, diagnostic=False):
    """Validate small admission receipts only; do not load Teacher weights.

    Cached mining/Projector lineage needs the imported Teacher identity, not a
    live Full network. Actual Teacher use still revalidates every weight file
    through load_external_teacher and _validate_bundle.
    """
    if _local_mode(config, manifest):
        return _validate_local_import(path, record, view, config, manifest)
    path = Path(path).resolve(strict=True)
    contract.require(contract.file_sha(path) == record["sha256"],
                     "Teacher import receipt changed")
    receipt = contract.read_json(path)
    from .modality_layout import layout_binding
    contract.require(receipt.get("schema") == SCHEMA and receipt.get("view") == view
                     and receipt.get("layout_binding") == layout_binding()
                     and receipt.get("manifest_sha256") == contract.json_hash(manifest)
                     and receipt.get("data_policy") == contract.DATA_POLICY
                     and receipt.get("geometry_contract") == contract.geometry_contract()
                     and receipt.get("dataset498_root") == manifest["dataset498_root"],
                     "Teacher import belongs to a different release/source")
    contract.require_artifact_sources(receipt.get("adapter_source_hashes"), path,
                                      "teacher_" + view)
    ready_path = verified(receipt["ready"])
    ready = contract.read_json(ready_path)
    contract.require(ready.get("geometry_contract") == contract.geometry_contract(),
                     "Teacher READY geometry differs or is historical")
    from .modality_layout import layout_binding
    contract.require(ready.get("schema") == READY_SCHEMA and ready.get("status") == "READY"
                     and ready.get("view") == view and ready.get("channels") == CHANNELS[view]
                     and ready.get("layout_binding") == layout_binding()
                     and ready.get("manifest_sha256") == contract.json_hash(manifest)
                     and ready.get("student_preprocessing_qc") == manifest["student_preprocessing_qc"],
                     "Teacher READY receipt differs from imported release/view")
    if not diagnostic:
        contract.require(ready.get("diagnostic") is False and ready.get("completed") is True,
                         "Formal mining lineage requires a completed Teacher admission")
    return receipt, {"path": str(path), "sha256": record["sha256"]}


def load_external_teacher(path, record, view, config, manifest, diagnostic=False):
    if _local_mode(config, manifest):
        receipt, binding = _validate_local_import(path, record, view, config, manifest)
        checkpoint = verified(receipt["selected_checkpoint"])
        network_weights, plans = _local_weights(checkpoint, view)
        return {"network_weights": network_weights, "plans": plans,
                "external_provenance": dict(receipt)}, binding
    receipt, binding = validate_import_binding(path, record, view, config, manifest, diagnostic)
    ready_path = verified(receipt["ready"])
    ready, paths, hashes, plans, weights = _validate_bundle(
        ready_path.parent, ready_path, view, manifest, diagnostic)
    contract.require(receipt["selected_checkpoint"]["sha256"] == hashes["selected_checkpoint"]
                     and receipt["sources"]["teacher_weights"]["sha256"] == hashes["teacher_weights"],
                     "Imported Teacher source binding differs")
    return {"network_weights": weights["network_weights"], "plans": plans,
            "external_provenance": dict(receipt, ready=ready)}, \
           binding


__all__ = ["import_teacher", "load_external_teacher", "validate_import_binding", "validate_source", "verified"]
