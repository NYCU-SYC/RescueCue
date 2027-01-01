"""Exercise local preparation and negative checks without any private data."""
import tempfile
import unittest
from pathlib import Path

import SimpleITK as sitk

from rescuecue import contract as c, data, external_teachers, local
from rescuecue.native.trainer import PreparedValidationDataset
from workflows.demo import make_inputs


class LocalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = make_inputs(self.root)

    def test_overlap_and_duplicate_cases(self):
        path = self.root / "splits.csv"
        for row in ("sampleB,pA,val", "sampleB,ＰＡ,val", "sampleA,pB,val", "../sampleB,pB,val",
                    "sampleB,,val", "sampleB,pB,test"):
            path.write_text(f"case_id,patient_id,split\nsampleA,pA,train\n{row}\n", encoding="utf-8")
            with self.assertRaises(c.CRPDContractError):
                local.read_split(path)

    def test_missing_channel(self):
        (self.root / "raw/imagesTr/sampleB_0002.nii.gz").unlink()
        with self.assertRaises(c.CRPDContractError):
            local.inputs(self.config)

    def test_repeated_exams_stay_with_one_patient(self):
        path = self.root / "splits.csv"
        path.write_text("case_id,patient_id,split\nA1,pA,train\nA2,pA,train\nB1,pB,val\n", encoding="utf-8")
        cases, _ = local.read_split(path)
        role = c.assign_roles(cases)["0"]
        self.assertEqual(role["student_fit"], ["A1", "A2"])
        self.assertEqual(role["counts"]["student_fit"], {"groups": 1, "examinations": 2})
        for split in ("V", "T"):
            cases[1]["split"] = split
            with self.assertRaisesRegex(c.CRPDContractError, "crosses"):
                c.assign_roles(cases)

    def test_study_identity_requires_matching_provenance_and_audit(self):
        path = self.root / "audit.txt"
        path.write_bytes(b"synthetic audit")
        artifact = {"path": str(path), "bytes": path.stat().st_size, "sha256": c.file_sha(path)}
        case = {"identity_provenance": {"identity_scope": "verified_patient"}}
        study = dict(data_policy=c.DATA_POLICY, identity_scope="verified_patient", cases=[case],
                     cohort_identity_audit={"status": "PASS", "artifact": artifact})
        self.assertEqual(c.require_study_identity(study), artifact)
        for invalid in (dict(identity_scope="exploratory_proxy"),
                        dict(cases=[case, {"identity_provenance": {"identity_scope": "exploratory_proxy"}}]),
                        dict(cohort_identity_audit=None),
                        dict(cohort_identity_audit={"status": "FAIL", "artifact": artifact})):
            with self.subTest(invalid=invalid), self.assertRaises(c.CRPDContractError):
                c.require_study_identity({**study, **invalid})
        path.write_bytes(b"synthetic edit!")
        with self.assertRaisesRegex(c.CRPDContractError, "audit artifact changed"):
            c._study_inputs(study)

    def test_zero_margins_are_retained_for_all_views(self):
        root = self.root / "raw/imagesTr"
        for channel in ("0000", "0001"):
            path = root / f"sampleA_{channel}.nii.gz"
            image = sitk.ReadImage(str(path))
            data_array = sitk.GetArrayFromImage(image)
            data_array[:, :6, :] = 0
            data_array[:, :, -8:] = 0
            cropped = sitk.GetImageFromArray(data_array)
            cropped.CopyInformation(image)
            sitk.WriteImage(cropped, str(path))
        manifest = data.prepare(self.config)
        case = next(c for c in manifest["cases"] if c["case_token"] == "sampleA")
        geometry = c.read_json(case["source_cache_properties"]["path"])
        self.assertEqual(geometry["bbox_used_for_cropping"], [[0, 2], [0, 40], [0, 48]])
        self.assertEqual(geometry["shape_after_resampling"], [2, 512, 512])
        for actual, expected in zip(geometry["spacing_after_resampling"], [3.0, 0.7 * 40 / 512, 0.7 * 48 / 512]):
            self.assertAlmostEqual(actual, expected)

    def test_invalid_mask(self):
        path = self.root / "raw/labelsTr/sampleA.nii.gz"
        sitk.WriteImage(sitk.ReadImage(str(path)) * 2, str(path))
        with self.assertRaisesRegex(c.CRPDContractError, "binary"):
            data.prepare(self.config)

    def test_teacher_provenance_before_weight_loading(self):
        manifest = data.prepare(self.config)
        checkpoint = self.root / "full.pth"
        checkpoint.write_bytes(b"not a model")
        metadata = {"view": "full", "source": "synthetic", "sha256": c.file_sha(checkpoint),
                    "channels": ["T1", "T1c", "T2"], "training_case_ids": ["sampleA"]}
        for field, value, error in (("channels", ["T1", "T2", "T1c"], "channel order"),
                                    ("training_case_ids", ["sampleB"], "roster"),
                                    ("sha256", "0" * 64, "hash")):
            c.atomic_json(str(checkpoint) + ".json", {**metadata, field: value})
            with self.assertRaisesRegex(c.CRPDContractError, error):
                external_teachers.import_teacher(checkpoint, "full", self.config, manifest)
        self.assertFalse((self.root / "prepared/imported_teachers/full.json").exists())

    def test_prepare_and_verify(self):
        manifest = data.prepare(self.config)
        c.validate_manifest(manifest, formal=True)
        data._load_manifest(self.root / "prepared/manifest.json")
        self.assertNotIn("approved_split_sha256", manifest["data_policy"])
        self.assertEqual(manifest["roles"]["0"]["student_fit"], ["sampleA"])
        self.assertEqual(manifest["roles"]["0"]["monitor"], ["sampleB"])
        for case in manifest["cases"]:
            self.assertEqual(case["outputs"]["data"]["shape"], [3, 2, 512, 512])
            geometry = c.read_json(case["source_cache_properties"]["path"])
            self.assertEqual(geometry["bbox_used_for_cropping"], [[0, 2], [0, 40], [0, 48]])
        validation = PreparedValidationDataset(manifest)
        self.assertEqual(list(validation.keys()), ["sampleB"])
        image, target, _ = validation.load_case("sampleB")
        self.assertEqual(image.shape, (2, 2, 512, 512))
        self.assertFalse((target == 1).any())
        with self.assertRaises(c.CRPDContractError):
            c.check_config_binding({"schema": c.STUDY_CONFIG}, manifest)
        with (self.root / "splits.csv").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(c.CRPDContractError, "split"):
            c.validate_manifest(manifest)

    def test_replaced_input_is_rejected(self):
        manifest = data.prepare(self.config)
        (self.root / "raw/imagesTr/sampleA_0000.nii.gz").write_bytes(b"replaced")
        with self.assertRaisesRegex(c.CRPDContractError, "Raw file changed"):
            c.validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
