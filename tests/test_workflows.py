"""Packaging and integration tests with real networks and disposable NIfTI inputs."""
import argparse
import importlib.metadata
import tempfile
import unittest
from pathlib import Path

import torch

from rescuecue import contract as c, data, external_teachers, training
from rescuecue.native import commit
from rescuecue.networks import build_network, model_plans_for_view
from workflows import teachers, train
from workflows.demo import make_inputs


REPOSITORY = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_nnunet_dependency(self):
        self.assertEqual(importlib.metadata.version("nnunetv2"), "2.5.1")
        self.assertTrue((c.nnunet_root() / "training/nnUNetTrainer/nnUNetTrainer.py").is_file())

    def test_rescuecue_source_boundary(self):
        self.assertEqual(c.PACKAGE, REPOSITORY / "rescuecue/RescueCue")
        sources = c.source_hashes()
        self.assertEqual(sources["networks.py"], c.file_sha(c.PACKAGE / "networks.py"))
        self.assertIn("nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py", sources)
        self.assertFalse(any(key.startswith(("nnUNet/", "RescueCue/")) for key in sources))
        with self.assertRaisesRegex(c.CRPDContractError, "overlaps code"):
            train.plan(self.args, dict(self.cfg, output_root=str(REPOSITORY / "runs/prepared")))

    def test_rescuecue_method_identity(self):
        policy = self.cfg["recipe"]["data_policy"]
        self.assertEqual(policy["method"], "RescueCue")
        self.assertEqual(policy["protocol_id"], c.LOCAL_CONFIG)
        path = self.root / "epochs/epoch_000001.pth"
        path.parent.mkdir()
        path.write_bytes(b"synthetic checkpoint for receipt validation")
        history = commit.validation_history({"mean_fg_dice": [0.4], "ema_fg_dice": [0.4]}, 1)
        metadata = dict(arm=policy["method"], seed=17, epoch_completed=1, successful_updates=250,
                        runner_kind="nnunet_native_epoch", validation_scope="V_random50_patch_pseudo_dice",
                        validation_history=history)
        receipt = commit.publish_receipt(self.root, metadata, path)
        self.assertEqual(commit.validate_receipt(receipt, self.root), path.resolve())
        with self.assertRaisesRegex(RuntimeError, "arm/seed"):
            commit.validate_receipt(dict(receipt, arm="other"), self.root)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cfg = make_inputs(self.root)
        self.args = argparse.Namespace(config=self.root / "config.json",
                                       start_at="prepare", stop_after="export", resume=False,
                                       external_teachers=False)

    def test_teacher_update_schedule(self):
        self.assertEqual(teachers.learning_rate(0), 0.0005)
        last = float("inf")
        for i in range(c.TOTAL_STEPS):
            lr = teachers.learning_rate(i)
            self.assertEqual(lr, 0.0005 * (1 - i / 125000) ** 0.9)
            self.assertLess(lr, last)
            last = lr
        self.assertGreater(last, 0)
        with self.assertRaises(c.CRPDContractError):
            teachers.learning_rate(c.TOTAL_STEPS)

    def test_student_epoch_schedule(self):
        optimizer = argparse.Namespace(param_groups=[{}])
        scheduler = training.EpochPolyLR(optimizer)
        for step in range(c.TOTAL_STEPS):
            scheduler.step(step // c.STEPS_PER_EPOCH)
            expected = 0.0005 * (1 - (step // 250) / 500) ** 0.9
            self.assertEqual(optimizer.param_groups[0]["lr"], expected)

    def test_plan(self):
        commands = train.plan(self.args, self.cfg)
        self.assertEqual(tuple(commands), train.STAGES)
        self.assertEqual(commands["full"][-4:], ["--view", "full", "--steps", "125000"])
        self.assertEqual(commands["shared"][-4:], ["--view", "shared", "--steps", "125000"])
        self.assertEqual(commands["student"][-2:], ["--mode", "formal"])
        self.assertEqual(commands["export"][-1], str(self.root / "student.pth"))
        self.args.external_teachers = True
        external = train.plan(self.args, self.cfg)
        self.assertNotIn("full", external)
        self.assertNotIn("shared", external)
        self.assertIn("register-full", external)
        self.args.start_at, self.args.resume = "student", True
        resumed = train.plan(self.args, self.cfg)
        self.assertEqual(resumed["student"][-2], "--resume-receipt")
        self.assertEqual(tuple(resumed), ("student", "export"))

    def test_guardrails(self):
        self.assertEqual(self.cfg["recipe"]["student_seeds"], [17])
        for seed in (29, 43, 17.5):
            with self.subTest(seed=seed), self.assertRaisesRegex(c.CRPDContractError, "fixed to 17"):
                training.StageRunner(self.cfg, stage="student", seed=seed, device="cpu")
        same = {"full": "same.pth", "shared": "same.pth"}
        with self.assertRaisesRegex(c.CRPDContractError, "distinct"):
            teachers.destinations(dict(self.cfg, teacher_sources=same))
        with self.assertRaisesRegex(c.CRPDContractError, "local-data"):
            teachers.destinations(dict(self.cfg, schema=c.STUDY_CONFIG))
        data.prepare(self.cfg)
        with self.assertRaisesRegex(c.CRPDContractError, "125000"):
            teachers.fit(self.cfg, "shared", 1, "cpu")
        self.cfg = make_inputs(self.root / "diagnostic")
        data.prepare(dict(self.cfg, diagnostic=True, diagnostic_patch_size=[2, 32, 32]))
        with self.assertRaisesRegex(c.CRPDContractError, "scope mismatch"):
            teachers.fit(self.cfg, "shared", 1, "cpu")
        self.assertFalse((self.root / "shared.pth").exists())

    def test_both_teachers_update_and_register(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        cfg = dict(self.cfg, diagnostic=True, diagnostic_patch_size=[2, 32, 32])
        manifest = data.prepare(cfg)
        for view in ("full", "shared"):
            with self.subTest(view=view):
                path = teachers.fit(cfg, view, 2, "cpu", diagnostic=True)
                sidecar = c.read_json(str(path) + ".json")
                self.assertEqual(sidecar["training_case_ids"], ["sampleA"])
                state = training.load_state(self.root / f"prepared/teacher_training/{view}_latest.pth")
                self.assertEqual(state["stream"]["cases"], manifest["roles"]["0"]["student_fit"])
                self.assertEqual(state["stream"]["seed"], 17 if view == "shared" else 20260917)
                self.assertEqual(sidecar["training"]["sampling_seed"], state["stream"]["seed"])
                self.assertEqual(sidecar["training"]["seed"], state["stream"]["seed"])
                self.assertEqual(sidecar["sha256"], c.file_sha(path))
                self.assertEqual(sidecar["channels"], c.CHANNELS[view])
                from rescuecue.inference import _weights_sha
                binding = sidecar["training"]
                self.assertEqual(binding["initialization_seed"], c.initialization_seed(view))
                self.assertEqual(binding["initialization_seed"], self.cfg["recipe"]["teacher_initialization_seed"][view])
                self.assertEqual(binding["scheduler"], "update_poly")
                self.assertEqual(state["optimizer"]["param_groups"][0]["lr"], teachers.learning_rate(1, 2))
                del state
                self.assertEqual(binding["geometry_contract"], c.geometry_contract())
                training.seed_everything(binding["initialization_seed"])
                initial = build_network(model_plans_for_view(view), view=view)
                self.assertEqual(_weights_sha(initial.state_dict()), binding["initialization_sha256"])
                if view == "shared":
                    training.seed_everything(c.STUDENT_SEED)
                    student = build_network()
                    self.assertNotEqual(_weights_sha(student.state_dict()), binding["initialization_sha256"])
                    del student
                weights = training.load_state(path)
                self.assertTrue(any(not torch.equal(w, weights[k]) for k, w in initial.state_dict().items()))
                receipt = external_teachers.import_teacher(path, view, cfg, manifest)
                training.register_component(cfg, manifest, 0, view, receipt["path"], True)
                model, _ = training._load_frozen_teacher(cfg, manifest, 0, view, "cpu", True)
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))
                with self.assertRaisesRegex(c.CRPDContractError, "overwrite"):
                    teachers.fit(cfg, view, 1, "cpu", diagnostic=True)
                self.assertEqual(c.file_sha(path), sidecar["sha256"])


if __name__ == "__main__":
    unittest.main()
