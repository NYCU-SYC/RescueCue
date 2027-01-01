"""Small CPU checks. No files, weights, or patient data are required."""
import unittest

import numpy as np
import torch

from rescuecue import contract as c
from rescuecue.case_geometry import inverse_probability_to_native, preprocess_pair
from rescuecue.core import ResidualProjector, kd_weight, protected_kl, useful_residual
from rescuecue.cues import compute_cues
from rescuecue.inference import _source_data_plans, _student_recipe, predict_array
from rescuecue.matching import match_components, mine_case
from rescuecue.networks import select_view


class RescueCueTests(unittest.TestCase):
    def test_student_compatibility_preserves_source_policy(self):
        current = c.source_hashes()
        self.assertEqual(_student_recipe(current, c.DATA_POLICY)["student_seeds"], [17])
        # Reconstruct the exact archived manifests from the unchanged dependencies.
        archived = {**current,
            "case_geometry.py": "f2b092b5ce359c15090d6cd4370c7eda18edffc44b08065c3405ada3f72b97f9",
            "contract.py": "b7422547c68f6945d54317adb92ad497fcd8f769cf3b83186ab4f04013c1db53",
            "data.py": "484f50ae81264f220d8051e2a99882b3b5ad2e53b2f3884ef00d18c17bf76517",
            "external_teachers.py": "c3e23c16b42ed7bd903e5d8cdbc6bee0ff143a1c572e63eed3df58b310b3553e",
            "inference.py": "55aeeb87e082455ddce15020ae21da95934c74d9adf7cc1cb1f2330ace15da5e",
            "local.py": "cb2165e04f09550746a4b106f3905086096adb2797554d044a8b0906110233b9",
            "matching.py": "817a700ab709ce7ebdf460f86ee77f66cdfc58127d260b2f9262fde7932b3509",
            "preprocessing/__init__.py": "a03e82e21cb9c2b7b8bb39f4245415bc91146c64cf68378831b622529c9de07c",
            "preprocessing/default_preprocessor.py": "694b3858f97b975b3edd8ad17559b71b7c0200b0f4fe2663214a7d3302ff9d13",
        }
        previous = {**archived, "inference.py": "28d7cd4e6218ec275e63256e6e4e4d6d6d575ea8afb1f216e1597ec70f48e3f0"}
        original = {**previous,
                    "contract.py": "ad0d94598936a4a64969d0ae8c66db972ce965dbe2b4c72a422bc840959e2686",
                    "data.py": "dd4e86519b80771a98da78adbfdf9d6265fc8532b822adb159339a8fac7ea4c5",
                    "training.py": "2eadc6fd21518e0597d11889ec3ac927701b93485adf0025a0c46757ff3ce341"}
        cropped = {**current,
            "case_geometry.py": "c560bb3028bb4c5c45feb49ac53ac23db7a50978bfb6d9e2f094c9298a9aade3",
            "contract.py": "5cdcfb63ea75f5450e991e319fe9031345b48c98d7817d8d90c357de7d6a2cb7",
            "data.py": "f4adfb32b5cd79b3ad5593396c50d89797678e3a495e1611c39b33347cf5d9e3",
            "external_teachers.py": "cac0a05687dda8bfca2bfde100feb89315c839260190710fe1d6a1fa577d7540",
            "inference.py": "5b7f1966929c85779c8ab85c34231088ec5e3038fd9a8e7462333617539f26b7",
            "local.py": "f701e9832955377bc3a7610405892792b0e7cac4aff6dc6b70d3de9314bc6d55",
            "preprocessing/default_preprocessor.py": "4736631e9162eea1ab8d031641c11ffcf8bef54b78296a26db89871005adaa38",
        }
        from rescuecue.inference import _cropped_geometry, _student_geometry
        geometry = _cropped_geometry()
        self.assertEqual(_student_geometry(current), c.geometry_contract())
        self.assertEqual(_student_geometry(cropped), geometry)
        for base in (c.DATA_POLICY, c.local_policy("a" * 64)):
            policy = dict(base, spatial_preprocessing=geometry["policy"], geometry_schema=geometry["schema"],
                          prepared_data_plans_sha256=geometry["prepared_data_plans_sha256"],
                          effective_spacing=geometry["spacing_zyx"])
            self.assertEqual(_student_recipe(cropped, policy)["data_policy"], policy)
            for sources, invalid in ((current, policy), (cropped, base)):
                with self.assertRaises(c.CRPDContractError):
                    _student_recipe(sources, invalid)
        study = dict(c.DATA_POLICY, monitor_split="U", monitor_is_out_of_fit=False)
        proxy = dict(study, identity_scope="exploratory_proxy")
        for sources in (previous, archived):
            self.assertEqual(_student_recipe(sources, study)["data_policy"], study)
        self.assertEqual(_student_recipe(original, proxy)["data_policy"], proxy)
        for sources, policy in ((original, study), (current, proxy), (previous, proxy),
                                (archived, c.DATA_POLICY), ({**archived, "networks.py": "0" * 64}, study)):
            with self.assertRaises(c.CRPDContractError):
                _student_recipe(sources, policy)
        with self.assertRaises(c.CRPDContractError):
            c.require_artifact_sources(archived, None, "checkpoint")

    def test_channel_order_and_recipe(self):
        channels = torch.arange(3).reshape(3, 1, 1, 1)
        for view, order in (("student", [0, 1]), ("shared", [0, 1]), ("full", [0, 2, 1])):
            self.assertEqual(select_view(channels, view).flatten().tolist(), order)
        self.assertTrue(c.validate_plans(c.load_archived_plans()))
        self.assertEqual(c.geometry_contract()["patch_size"], [16, 512, 512])
        self.assertEqual([kd_weight(i) for i in (49, 50, 99, 499)], [0, 0.005, 0.25, 0.25])
        with self.assertRaises(c.CRPDContractError):
            c.method_config({"method": {"cues": False}})

    def test_signed_residual_and_direction_gate(self):
        truth = torch.tensor([1, 0, 1, 0]).view(1, 1, 1, 4)
        shared = torch.full_like(truth, 0.5, dtype=torch.float32)
        full = torch.tensor([0.9, 0.1, 0.1, 0.9], requires_grad=True).view_as(truth)
        residual, useful = useful_residual(full, shared, truth)
        self.assertEqual(useful.flatten().tolist(), [True, True, False, False])
        self.assertFalse(residual.requires_grad)
        torch.testing.assert_close(residual.flatten(), torch.tensor([0.4, -0.4, 0.0, 0.0]))
        logits = torch.zeros(1, 2, 1, 1, 4, requires_grad=True)
        loss, stats = protected_kl(logits, full, truth, truth, torch.ones_like(truth).bool())
        loss.backward()
        self.assertEqual(stats["active_voxels"], 2)
        self.assertEqual(logits.grad[0, 1].sign().flatten().tolist(), [-1, 1, 0, 0])

    def test_local_cues_and_initial_correction(self):
        pair = torch.linspace(-1, 1, 2 * 40 * 40).reshape(1, 2, 1, 40, 40)
        # Input is source coverage, not a pre-eroded mask of eligible centers.
        coverage = torch.ones(1, 1, 40, 40, dtype=torch.bool)
        cues, _ = compute_cues(pair, coverage)
        self.assertEqual(tuple(cues.shape), (1, 8, 1, 40, 40))
        self.assertTrue(cues[0, :, 0, 20, 20].abs().sum() > 0)
        self.assertTrue((cues[0, :, 0, 0, 0] == 0).all())
        initial = ResidualProjector()(torch.ones(1, 65), cues[:, :, 0, 20, 20])
        self.assertEqual(initial.item(), 0.0)

    def test_mining_iou_includes_exactly_twenty_percent(self):
        policy = c.RECIPE["matching_policy"]
        self.assertEqual((policy["iou_comparator"], policy["iou_min"]), (">=", 0.20))
        # One 100-voxel reference component. Each prediction is a connected subset.
        gt = np.ones((1, 10, 10), dtype=np.uint8)
        for overlap, matched in ((19, False), (20, True), (21, True)):
            with self.subTest(overlap=overlap):
                pred = np.zeros_like(gt)
                pred.flat[:overlap] = 1
                direct = match_components(gt, pred)
                self.assertEqual(direct["matched_gt_ids"], [1] if matched else [])
                # The probability cutoff stays inclusive at 0.5, independent of IoU.
                probability = pred.astype(np.float32) * 0.5
                empty = np.zeros_like(probability)
                result = mine_case(gt, probability, empty, (1, 1, 1))
                self.assertEqual(result["rescue_native_ids"], [1] if matched else [])
                shared = mine_case(gt, gt.astype(np.float32), probability, (1, 1, 1))
                self.assertEqual(shared["rescue_native_ids"], [] if matched else [1])

    def test_native_mining(self):
        gt = np.zeros((3, 9, 12), dtype=np.uint8)
        gt[1, 1, 1] = 1
        full = gt.astype(np.float32)
        shared = np.zeros_like(full)
        shared[1, 1, 3] = 0.9  # Exactly 2 mm away: not hard background.
        shared[1, 1, 9] = 0.9
        result = mine_case(gt, full, shared, (1, 1, 1))
        self.assertEqual(result["rescue_native_ids"], [1])
        self.assertEqual(result["hard_native_ids"][1, 1, 3], 0)
        self.assertEqual(result["hard_native_ids"][1, 1, 9], 1)

    def test_archived_crop_and_inverse(self):
        from rescuecue.inference import _cropped_geometry
        plans = _source_data_plans(_cropped_geometry())
        pair = np.zeros((2, 5, 24, 32), dtype=np.float32)
        pair[:, 1:4, 4:20, 6:26] = np.arange(1, 21)
        pair[0, 2, 3, 5] = 1
        spacing = (4.4, 0.8, 0.8)
        data, props = preprocess_pair(pair, spacing, plans)
        self.assertEqual(props["bbox_used_for_cropping"], [[1, 4], [3, 20], [5, 26]])
        self.assertEqual(data.shape, (2, 4, 29, 36))
        np.testing.assert_allclose(props["spacing_after_resampling"], (2.993371, 0.468756, 0.468756))
        native = inverse_probability_to_native(
            np.full(data.shape[1:], 0.75, dtype=np.float32), props, plans, pair.shape[1:], spacing)
        expected = np.zeros(pair.shape[1:], dtype=np.float32)
        expected[1:4, 3:20, 5:26] = 0.75
        np.testing.assert_allclose(native, expected)
        with self.assertRaises(ValueError):
            preprocess_pair(np.zeros_like(pair), spacing, plans)

    def test_full_field_normalization(self):
        # Zeros around the anatomy must contribute to each channel's statistics.
        x = np.zeros((2, 2, 512, 512), dtype=np.float32)
        x[0, 0, 64:320, 128:384] = 4
        x[1, :, 160:240, 32:480] = 7
        data, props = preprocess_pair(x, (5.5, 0.4, 0.6), _source_data_plans())
        self.assertEqual(props["spacing_after_resampling"], [5.5, 0.4, 0.6])
        for actual, raw in zip(data, x):
            expected = (raw - raw.mean()) / raw.std()
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            self.assertLess(actual[0, 0, 0], 0)

    def test_full_field_and_inverse(self):
        plans = _source_data_plans()
        # A non-square scan with zero margins must not be cropped to its foreground.
        pair = np.zeros((2, 3, 24, 32), dtype=np.float32)
        pair[:, :, 4:20, 6:26] = 1
        spacing = (4.0, 0.8, 0.8)
        data, props = preprocess_pair(pair, spacing, plans)
        self.assertEqual(data.shape, (2, 3, 512, 512))
        self.assertEqual(props["bbox_used_for_cropping"], [[0, 3], [0, 24], [0, 32]])
        np.testing.assert_allclose(props["spacing_after_resampling"], (4.0, 0.8 * 24 / 512, 0.8 * 32 / 512))
        native = inverse_probability_to_native(
            np.full(data.shape[1:], 0.25, dtype=np.float32), props, plans, pair.shape[1:], spacing)
        self.assertEqual(native.shape, pair.shape[1:])
        np.testing.assert_allclose(native, 0.25, atol=1e-6)

    def test_tta8_undoes_every_flip_before_averaging(self):
        model = torch.nn.Conv3d(2, 2, 1, bias=False)
        torch.nn.init.dirac_(model.weight)
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
        pair = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
        logits = predict_array(model, pair, (3, 4, 5))
        self.assertEqual(len(inputs), 8)
        self.assertEqual(len({x[0, 0, 0, 0, 0].item() for x in inputs}), 8)
        torch.testing.assert_close(logits, pair)
        with self.assertRaises(c.CRPDContractError):
            predict_array(model, pair, (3, 4, 5), mirror_axes=())
        with self.assertRaises(c.CRPDContractError):
            predict_array(model, torch.zeros(3, 3, 4, 5), (3, 4, 5))


if __name__ == "__main__":
    unittest.main()
