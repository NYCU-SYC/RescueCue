"""Raw nnU-Net pairs and explicit patient splits for independent RescueCue runs."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import unicodedata
from pathlib import Path

from . import contract as c
from .modality_layout import PHYSICAL_CHANNEL_NAMES

SPLITS = {"train": "U", "val": "V"}
QC = {"schema": "rescuecue-local-replay-v1", "pair_matches_full": True,
      "validity_source": ["T1", "T2"], "geometry": c.SPATIAL_POLICY}


def read_split(path):
    """Parse one immutable CSV snapshot. Keep patient labels out of the case records."""
    payload = Path(path).read_bytes()
    rows = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    c.require(rows.fieldnames == ["case_id", "patient_id", "split"],
              "Expected CSV header case_id,patient_id,split")
    groups, seen, cases = {}, set(), []
    for row in rows:
        c.require(None not in row and all(row.values()), "Malformed or empty split field")
        case, patient, split = row["case_id"], row["patient_id"], row["split"]
        c.require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case) and
                  case.casefold() not in seen, "Invalid or duplicate case_id")
        c.require(patient == patient.strip() and patient.isprintable() and split in SPLITS,
                  "Use nonempty pseudonymous patient IDs and train or val")
        seen.add(case.casefold())
        normalized = unicodedata.normalize("NFKC", patient).casefold()
        group = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        c.require(groups.setdefault(group, split) == split, "Patient appears in both train and val")
        cases.append({"case_token": case, "group_token": group, "split": SPLITS[split],
                      "identity_provenance": "user_declared_patient_group"})
    c.require(set(groups.values()) == set(SPLITS), "Both train and val must contain patients")
    return sorted(cases, key=lambda v: v["case_token"]), hashlib.sha256(payload).hexdigest()


def inputs(config):
    """Reject incomplete or ambiguous rosters before writing any prepared data."""
    root = Path(config["raw_root"]).resolve(strict=True)
    output = Path(config["output_root"]).resolve()
    c.require(not output.is_relative_to(root) and not root.is_relative_to(output),
              "Prepared output and raw input directories must be separate")
    c.require(not output.exists() or not any(output.iterdir()), "Use a fresh, empty preparation directory")
    path = Path(config["splits_csv"]).resolve(strict=True)
    cases, digest = read_split(path)
    images, labels = root / "imagesTr", root / "labelsTr"
    expected_images, expected_masks, files = set(), set(), set()
    for case in cases:
        key = case["case_token"]
        channels = {name: images / f"{key}_{i:04d}.nii.gz" for i, name in enumerate(("t1", "t2", "t1c"))}
        mask = labels / f"{key}.nii.gz"
        for item in (*channels.values(), mask):
            c.require(item.is_file() and item.resolve().is_relative_to(root),
                      f"Missing input or path outside dataset: {item.name}")
            stat = item.stat()
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else item.resolve()
            c.require(identity not in files, "An input file is reused across cases or channels")
            files.add(identity)
        expected_images.update(p.name for p in channels.values())
        expected_masks.add(mask.name)
        case.update(modalities={name: str(p) for name, p in channels.items()}, gt=str(mask))
    for folder, expected in ((images, expected_images), (labels, expected_masks)):
        actual = {p.name for p in folder.iterdir() if p.name.lower().endswith((".nii", ".nii.gz"))}
        c.require(actual == expected, "NIfTI files do not exactly match splits.csv and the three channels")
    if (root / "dataset.json").exists():
        meta = c.read_json(root / "dataset.json")
        c.require(meta.get("channel_names") == PHYSICAL_CHANNEL_NAMES and
                  meta.get("labels") == {"background": 0, "tumor": 1} and
                  meta.get("file_ending") == ".nii.gz", "dataset.json disagrees with the RescueCue layout")
    plans = c.read_json(c.PACKAGE / "assets/dataset498_data_plans.json")
    metadata = {"schema": c.LOCAL_MANIFEST, "source_schema": c.LOCAL_CONFIG,
                "raw_root": str(root), "identity_scope": "declared_patient",
                "split_sha256": digest, "data_policy": c.local_policy(digest),
                "student_preprocessing_qc": QC, "cohort_identity_audit": None}
    return cases, path, plans, metadata


def verify_split(manifest):
    """Re-read the declared groups on admission, including after a resume."""
    from .data import _fingerprint

    source = manifest["source_manifest"]
    rows, digest = read_split(source["path"])
    c.require(digest == source["sha256"] == manifest["split_sha256"]
              and manifest["data_policy"] == c.local_policy(digest)
              and manifest["student_preprocessing_qc"] == QC
              and manifest["identity_scope"] == "declared_patient", "Local split or preparation policy changed")
    cases = manifest["cases"]
    c.require(len(cases) == len(rows) and all(
        all(case.get(k) == v for k, v in row.items()) for case, row in zip(cases, rows)),
        "Local case IDs, groups, or split assignments changed")
    root = Path(manifest["raw_root"])
    for case in cases:
        key = case["case_token"]
        for index, channel in enumerate(("t1", "t2", "t1c", "gt")):
            record = case["source"][channel]
            path = (root / "labelsTr" / f"{key}.nii.gz" if channel == "gt" else
                    root / "imagesTr" / f"{key}_{index:04d}.nii.gz")
            c.require(path.is_file() and path.resolve() == Path(record["path"]) and
                      _fingerprint(path) == record.get("fingerprint"),
                      "Raw file changed after local preparation")
    return [{name: [r["case_token"] for r in rows if r["split"] == code] for name, code in SPLITS.items()}]
