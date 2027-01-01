"""Validate externally produced T1c-independent preprocessing evidence.

Storage B selects channels from one 3C NPY; it does not itself make an
upstream crop/normalization/validity mask independent of T1c. This gate checks
a bound audit report, NOT raw images or the truth of the producer's claims.
Run the actual preprocessing replay before issuing a PASS receipt. Never
generate a real PASS receipt by copying a synthetic unit-test fixture.

Vendored unchanged into independently deployable method adapters.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

AUDIT_NAME = "NYCU_STUDENT_PREPROCESSING_AUDIT.json"
SCHEMA = "dataset498_student_preprocessing_qc_v1"
REPORT_SCHEMA = "dataset498_student_preprocessing_replay_v1"
FIELDS = ("student_voxels", "spatial_geometry", "crop", "validity", "normalization")
PREPROCESSING = {
    "source_channels": ["T1", "T2"],
    "spatial_anchor": "T1",
    "crop_basis": "T1_T2_only",
    "normalization_basis": "per_channel_T1_T2_only",
    "validity_basis": "T1_T2_only",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _safe_report(root: Path, value) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("preprocessing evidence requires a relative POSIX path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or ":" in value:
        raise ValueError("preprocessing evidence must stay inside the dataset root")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or path.suffix != ".json" or not path.is_file():
        raise ValueError("preprocessing evidence must be a JSON file inside the dataset root")
    return path


def validate_student_preprocessing_qc(root: str | Path,
                                      split_file: str | Path | None = None) -> dict:
    root = Path(root).resolve(strict=True)
    split = Path(split_file) if split_file is not None else root / "splits_final.json"
    meta_path, plans_path = root / "dataset.json", root / "nnUNetPlans.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    count = metadata.get("numTraining")
    if type(count) is not int or count <= 0:
        raise ValueError("preprocessing QC requires positive numTraining")
    receipt_path = root / AUDIT_NAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    binding = {"dataset_json_sha256": _sha256(meta_path),
               "plans_json_sha256": _sha256(plans_path),
               "split_sha256": _sha256(split)}
    expected = {"schema": SCHEMA, "status": "PASS", "case_count": count,
                "preprocessing": PREPROCESSING, **binding}
    if not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Student preprocessing receipt is failed, stale, or not T1/T2-only")
    if not _digest(receipt.get("report_sha256")):
        raise ValueError("preprocessing replay report SHA256 is required")
    report_path = _safe_report(root, receipt.get("report"))
    if _sha256(report_path) != receipt["report_sha256"]:
        raise ValueError("preprocessing replay report hash differs")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report_expected = {"schema": REPORT_SCHEMA, "status": "PASS", "case_count": count, **binding}
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in report_expected.items()):
        raise ValueError("preprocessing replay report is failed, stale, or incomplete")
    if not _digest(report.get("producer_code_sha256")) or not _digest(report.get("source_manifest_sha256")):
        raise ValueError("preprocessing replay must identify its producer and raw source manifest")
    folds = json.loads(split.read_text(encoding="utf-8"))
    if not isinstance(folds, list) or not folds:
        raise ValueError("preprocessing replay requires a frozen nonempty split")
    roster = None
    for fold in folds:
        if not isinstance(fold, dict):
            raise ValueError("invalid preprocessing split")
        train, val = fold.get("train"), fold.get("val")
        if (not isinstance(train, list) or not isinstance(val, list) or not train or not val
                or any(not isinstance(c, str) or not c for c in train + val)):
            raise ValueError("invalid preprocessing split case IDs")
        combined = train + val
        current = set(combined)
        if len(current) != len(combined) or len(current) != count:
            raise ValueError("preprocessing split has duplicate, overlap, or missing cases")
        if roster is not None and roster != current:
            raise ValueError("preprocessing fold rosters differ")
        roster = current
    cases = report.get("cases")
    if not isinstance(cases, dict) or set(cases) != roster:
        raise ValueError("preprocessing replay must cover every frozen-split case exactly")
    for case_id, evidence in cases.items():
        if not isinstance(evidence, dict):
            raise ValueError(f"invalid preprocessing evidence: {case_id}")
        reference = evidence.get("reference")
        if (not isinstance(reference, dict) or set(reference) != set(FIELDS)
                or any(not _digest(reference[f]) for f in FIELDS)):
            raise ValueError(f"missing preprocessing field hashes: {case_id}")
        for perturbation in ("t1c_removed", "t1c_poisoned"):
            if evidence.get(perturbation) != reference:
                raise ValueError(f"T1c-dependent Student preprocessing: {case_id}/{perturbation}")
    return {"student_preprocessing_audit_sha256": _sha256(receipt_path),
            "student_preprocessing_report_sha256": receipt["report_sha256"]}
