"""Single-GPU, one-pair Teacher/projector/Student lifecycle with exact input replay.

All optimizers own exactly one learned model. Bank networks are plain external
objects; they never become children of the Student or enter its state_dict.
"""
from __future__ import annotations

import copy
import math
import os
import random
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .contract import (CHANNELS, check_config_binding, recipe_for, EPOCHS, PLANS_SHA256, PROJECTOR_STEPS,
                       RECIPE, ROLE_SEED, STEPS_PER_EPOCH, STUDENT_SEED, TOTAL_STEPS,
                       atomic_json, atomic_torch_save, file_sha, json_hash,
                       load_archived_plans, geometry_contract, read_json, require, runtime_fingerprint,
                       source_hashes, validate_manifest, validate_plans, method_config, initialization_seed)
from .modality_layout import layout_binding


def autocast(device):
    device = torch.device(device)
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def capture_rng():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def validate_rng(state):
    random.Random().setstate(state["python"])
    n = state["numpy"]
    np.random.RandomState().set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.Generator().set_state(state["torch"])
    require(all(torch.is_tensor(x) and x.dtype == torch.uint8 and x.ndim == 1 for x in state["cuda"]),
            "Invalid CUDA RNG state")
    require(not state["cuda"] or len(state["cuda"]) == torch.cuda.device_count(), "CUDA RNG device count changed")


def restore_rng(state):
    validate_rng(state)
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_state(path):
    # Only tensor/primitive CRPD checkpoints are accepted; no arbitrary pickled models.
    return torch.load(str(path), map_location="cpu", weights_only=True)


def _validate_weights(network, weights):
    current = network.state_dict()
    require(isinstance(weights, dict) and set(current) == set(weights), "Model parameter keys differ")
    for name, tensor in weights.items():
        require(torch.is_tensor(tensor) and tensor.shape == current[name].shape
                and tensor.dtype == current[name].dtype, f"Model tensor schema differs: {name}")
        require(bool(torch.isfinite(tensor).all()), f"Nonfinite model tensor: {name}")


class EpochPolyLR:
    """Explicit epoch convention, independent of torch _LRScheduler constructors."""
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.epoch = 0
        self.step(0)

    def step(self, epoch):
        require(type(epoch) is int and 0 <= epoch <= EPOCHS, "Invalid PolyLR epoch")
        self.epoch = epoch
        lr = RECIPE["initial_lr"] * (1 - epoch / EPOCHS) ** RECIPE["poly_power"]
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def state_dict(self):
        return {"schema": "crpd-poly-v1", "epoch": self.epoch, "timing": "before_epoch",
                "initial_lr": RECIPE["initial_lr"], "power": 0.9, "epochs": 500}

    def load_state_dict(self, state):
        expected = self.state_dict()
        require(set(state) == set(expected) and all(state[k] == expected[k] for k in expected if k != "epoch"),
                "PolyLR recipe changed")
        self.step(state["epoch"])


def _manifest(config, manifest=None):
    result = read_json(config.get("manifest", str(Path(config["output_root"]) / "manifest.json"))) if manifest is None else manifest
    check_config_binding(config, result)
    return validate_manifest(result)


def _bank_record(config, manifest, diagnostic):
    path = Path(config["output_root"]) / "bank.json"
    if not path.is_file() and config.get("teacher_root"):
        source_root = Path(config["teacher_root"])
        require(source_root.resolve() != Path(config["output_root"]).resolve(), "teacher_root must identify another run")
        parent = _bank_record(dict(config, output_root=str(source_root), teacher_root=None), manifest, diagnostic)
        bank = copy.deepcopy(parent)
        bank["rotations"] = {"0": {}}
        from .external_teachers import validate_import_binding
        for view in ("full", "shared"):
            record = parent.get("rotations", {}).get("0", {}).get(view)
            require(isinstance(record, dict), f"Parent bank lacks {view} Teacher admission")
            receipt_path = Path(record["path"])
            if not receipt_path.is_absolute():
                receipt_path = source_root / receipt_path
            _, binding = validate_import_binding(receipt_path, record, view, config, manifest, diagnostic)
            bank["rotations"]["0"][view] = binding
        atomic_json(path, bank)
    require(path.is_file(), "CRPD bank.json is missing; run the teacher and projector stages first")
    bank = read_json(path)
    require(bank.get("schema") == "crpd-rescuecue-dataset498-combined3-bank-v6-geometryA" and bank.get("plans_sha256") == PLANS_SHA256,
            "Incompatible CRPD bank")
    require(bank.get("manifest_sha256") == json_hash(manifest), "Data or role manifest changed since bank creation")
    require(bank.get("data_policy") == manifest["data_policy"] and set(bank.get("rotations", {})) <= {"0"},
            "Bank is not the single-rotation all-training-data version")
    if not diagnostic:
        require(not bank.get("diagnostic"), "Diagnostic Teacher bank cannot be used for a formal run")
    return bank


def _component_checkpoint(config, manifest, rotation, view, diagnostic=False):
    bank = _bank_record(config, manifest, diagnostic)
    record = bank.get("rotations", {}).get(str(rotation), {}).get(view)
    require(isinstance(record, dict), f"Missing bank rotation {rotation} {view}")
    path = Path(record["path"])
    if not path.is_absolute():
        path = Path(config["output_root"]) / path
    require(path.is_file() and file_sha(path) == record["sha256"], f"Changed {view} bank checkpoint")
    if view in ("full", "shared"):
        from .external_teachers import load_external_teacher
        return load_external_teacher(path, record, view, config, manifest, diagnostic)
    state = load_state(path)
    expected_stage = "projector" if view == "projector" else "teacher"
    require(state.get("schema") == "crpd-rescuecue-dataset498-combined3-training-v6-geometryA" and state.get("stage") == expected_stage,
            "Bank checkpoint stage mismatch")
    require(state.get("rotation") == rotation and state.get("view") == view
            and state.get("layout_binding") == layout_binding(),
            "Bank rotation/view/physical-layout mismatch")
    require(state.get("geometry_contract") == geometry_contract(), "Component checkpoint geometry differs")
    require(state.get("plans_sha256") == PLANS_SHA256 and state.get("manifest_sha256") == json_hash(manifest),
            "Bank plans/roles/data binding mismatch")
    validate_plans(state["plans"])
    require(state.get("source_hashes") == source_hashes(), "Bank was built by different source code")
    expected_cases = manifest["roles"][str(rotation)]["projector_fit"]
    require(state.get("fitting_cases") == expected_cases and state.get("data_policy") == manifest["data_policy"],
            "Bank fitting cases/data policy differ from the complete U training roster")
    expected_seed = initialization_seed(view)
    require(state.get("seed") == expected_seed, "Bank initialization seed changed")
    require(state.get("recipe") == recipe_for(manifest["data_policy"]) and state.get("pretraining") == "none", "Unverified bank pretraining/recipe")
    if view == "projector":
        require(state.get("method") == method_config(config), "Projector method mismatch")
        _, mining_binding = _mining_context(config, manifest, diagnostic)
        require(state.get("mining_binding") == mining_binding, "Projector rescue/background bank changed")
        parents = state.get("bank_bindings", {})
        for parent_view in ("full", "shared"):
            parent = bank.get("rotations", {}).get(str(rotation), {}).get(parent_view, {})
            require(parents.get(parent_view, {}).get("sha256") == parent.get("sha256")
                    and isinstance(parent.get("sha256"), str),
                    "Projector was fitted against a different Teacher checkpoint")
    if not diagnostic:
        require(not state.get("diagnostic") and state.get("completed"), "Bank component has not completed its fixed budget")
        require(state.get("step") == state.get("applied_steps") ==
                (PROJECTOR_STEPS if view == "projector" else TOTAL_STEPS), "Bank successful update budget differs")
        require(state.get("iteration_counting") == "successful_optimizer_steps; AMP overflow retries same sample",
                "Bank update-counting contract differs")
    return state, {"path": str(path), "sha256": record["sha256"]}


def _mining_context(config, manifest, diagnostic):
    from .mining import load_mining_bank
    from .external_teachers import validate_import_binding
    path = Path(config.get("mining_bank", Path(config["output_root"]) / "mining_bank.json"))
    teacher_bank = _bank_record(config, manifest, diagnostic)
    expected = {}
    for view in ("full", "shared"):
        record = teacher_bank.get("rotations", {}).get("0", {}).get(view)
        require(isinstance(record, dict), f"Mining lineage lacks {view} Teacher receipt")
        receipt_path = Path(record["path"])
        if not receipt_path.is_absolute():
            receipt_path = Path(config["output_root"]) / receipt_path
        _, binding = validate_import_binding(receipt_path, record, view, config, manifest, diagnostic)
        expected[view] = binding["sha256"]
    bank = load_mining_bank(path, manifest=manifest, expected_teacher_hashes=expected, formal=not diagnostic)
    return bank, {"path": str(path.resolve()), "sha256": file_sha(path)}


def _load_frozen_teacher(config, manifest, rotation, view, device, diagnostic=False):
    from .networks import build_network, freeze
    state, binding = _component_checkpoint(config, manifest, rotation, view, diagnostic)
    saved = capture_rng()
    try:
        network = build_network(state["plans"], device="cpu", deep_supervision=False, view=view)
        _validate_weights(network, state["network_weights"])
        network.load_state_dict(state["network_weights"], strict=True)
        return freeze(network.to(device)), binding
    finally:
        restore_rng(saved)


class SharedBank:
    """Exact-order H/g provider. Residency changes never change the sampled case."""
    def __init__(self, config, manifest, device, diagnostic=False):
        self.config, self.manifest = config, manifest
        self.device, self.diagnostic = torch.device(device), diagnostic
        self.modules, self.bindings = {}, {}
        self.active = None
        self.group_rotation = {}
        for k, role in manifest["roles"].items():
            for group in role["groups"]["student_fit"]:
                require(group not in self.group_rotation, "Duplicate Student group assignment")
                self.group_rotation[group] = int(k)
        runtime = config.get("runtime", {})
        self.residency = runtime.get("bank_residency", "single")
        require(self.residency == "single", "One rotation keeps its one Shared Teacher/projector on the GPU; use bank_residency=single")
        for k in (0,):
            for view in ("shared", "projector"):
                _, binding = _component_checkpoint(config, manifest, k, view, diagnostic)
                self.bindings[f"{k}/{view}"] = binding

    def get(self, group):
        from .core import ResidualProjector
        from .networks import freeze
        require(group in self.group_rotation, "Student case is not in the U training roster")
        k = self.group_rotation[group]
        if k not in self.modules:
            teacher, _ = _load_frozen_teacher(self.config, self.manifest, k, "shared", "cpu", self.diagnostic)
            state, _ = _component_checkpoint(self.config, self.manifest, k, "projector", self.diagnostic)
            saved = capture_rng()
            try:
                projector = ResidualProjector()
                _validate_weights(projector, state["network_weights"])
                projector.load_state_dict(state["network_weights"], strict=True)
                freeze(projector)
            finally:
                restore_rng(saved)
            self.modules[k] = (teacher, projector)
        if self.residency == "single" and self.active is not None and self.active != k:
            for module in self.modules[self.active]:
                module.cpu()
        for module in self.modules[k]:
            module.to(self.device)
            module.eval()
        self.active = k
        return self.modules[k]


class StageRunner:
    def __init__(self, config, manifest=None, stage="student", rotation=0, view="shared", seed=STUDENT_SEED,
                 device="cuda", diagnostic=False, network=None, stream=None, probe_cases=None):
        from .core import ResidualProjector
        from .data import IndexedBatchStream
        from .networks import build_network
        require(stage in ("teacher", "projector", "student"), "Unknown training stage")
        require(stage != "student" or (type(seed) is int and seed == STUDENT_SEED),
                f"Student seed is fixed to {STUDENT_SEED}")
        require(int(os.environ.get("WORLD_SIZE", "1")) == 1 and
                not (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1),
                "CRPD v1 requires global batch one on one GPU; ordinary DDP is not equivalent")
        require(stage != "teacher", "Imported Teachers are frozen; Teacher training is disabled")
        self.config = copy.deepcopy(config)
        self.method = method_config(config)
        self.manifest = _manifest(config, manifest)
        self.recipe = recipe_for(self.manifest["data_policy"])
        self.diagnostic = bool(diagnostic)
        validate_manifest(self.manifest, formal=not self.diagnostic)
        require(type(rotation) is int and rotation == 0, "Single-rotation CRPD only accepts rotation 0")
        require(network is None or self.diagnostic, "Injected test network is diagnostic-only")
        self.device = torch.device(device)
        require(self.device.type in ("cpu", "cuda"), "Only CPU and CUDA are supported")
        require(self.device.type != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
        self.stage, self.rotation = stage, rotation
        self.probe_cases = None if probe_cases is None else sorted(set(probe_cases))
        require(self.probe_cases is None or (stage == "projector" and diagnostic and self.probe_cases),
                "Projector subset fits are explicit diagnostic probes only")
        self.view = "projector" if stage == "projector" else ("student" if stage == "student" else view)
        require(self.view in ("full", "shared", "projector", "student"), "Invalid Teacher view")
        self.seed = seed if stage == "student" else initialization_seed(self.view)
        seed_everything(self.seed)
        self.plans = load_archived_plans()
        self.source = source_hashes()
        self.runtime = runtime_fingerprint()
        self.step = self.applied_steps = 0
        self.attempted_steps = self.amp_overflow_count = 0
        self._update_in_progress = self._failed_update = False
        self.budget = PROJECTOR_STEPS if stage == "projector" else TOTAL_STEPS
        self.network = (network if network is not None else
                        ResidualProjector() if stage == "projector" else
                        build_network(self.plans, device="cpu", deep_supervision=True, view="student")).to(self.device)
        self.network.train()
        from .inference import _weights_sha
        self.initialization_sha256 = _weights_sha(self.network.state_dict())
        self.injected_network = network is not None
        self.scheduler = None
        if stage == "projector":
            self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=1e-3, weight_decay=1e-4,
                                               betas=(0.9, 0.999), eps=1e-8, amsgrad=False, foreach=False)
        else:
            self.optimizer = torch.optim.SGD(self.network.parameters(), lr=0.0005, momentum=0.99,
                                             nesterov=True, weight_decay=3e-5, foreach=False)
            self.scheduler = EpochPolyLR(self.optimizer)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.device.type == "cuda" and stage != "projector")
        self.sample_generator = torch.Generator(device="cpu").manual_seed(ROLE_SEED + 100 * rotation + 4)
        self.target_sum = self.target_count = 0.0
        self.bank, self.teachers = None, {}
        self.bank_bindings = {}
        self.mining_binding = None
        self.source_migrations = {}
        role = self.manifest["roles"][str(rotation)]
        self.fitting_cases = role[{"projector": "projector_fit", "student": "student_fit"}[stage]]
        if self.probe_cases is not None:
            require(set(self.probe_cases) <= set(self.fitting_cases), "Probe contains cases outside U")
            self.fitting_cases = self.probe_cases
        runtime = config.get("runtime", {})
        self.chunk_voxels = int(runtime.get("chunk_voxels", 65536))
        require(self.chunk_voxels > 0, "Invalid projector chunk size")
        requested_backend = runtime.get("backend", "auto")
        require(requested_backend in ("auto", "reference", "optimized"), "Unknown objective backend")
        self.backend = "reference"
        if requested_backend != "reference":
            profile_path = Path(runtime.get("equivalence_profile", Path(config["output_root"]) / "benchmark.json"))
            proof = read_json(profile_path) if profile_path.is_file() else {}
            admitted = (proof.get("schema") == "crpd-benchmark-v1" and proof.get("status") == "PASS"
                        and proof.get("plans_sha256") == PLANS_SHA256 and proof.get("full_archived_patch") is True
                        and proof.get("full_patch_equivalence", {}).get("pass") is True
                        and proof.get("full_patch_equivalence", {}).get("atol") == 1e-6
                        and proof.get("full_patch_equivalence", {}).get("rtol") == 1e-5
                        and proof.get("runtime") == self.runtime and proof.get("chunk_voxels") == self.chunk_voxels
                        and all(proof.get("source_hashes", {}).get(name) == self.source[name]
                                for name in ("core.py", "cues.py", "networks.py", "training.py"))
                        and proof.get("method") == self.method)
            if requested_backend == "optimized":
                require(admitted, "Optimized backend requires matching full-patch equivalence evidence; run benchmark or use auto/reference")
            if admitted:
                self.backend = "optimized"
        stream_seed = self.seed if stage == "student" else ROLE_SEED + 100 * rotation + 5
        stream_cases = self.fitting_cases
        if stage in ("projector", "student") and not self.method["segmentation_only"]:
            mining, self.mining_binding = _mining_context(config, self.manifest, self.diagnostic)
            if mining.get("_source_migration"):
                self.source_migrations["mining_bank"] = mining["_source_migration"]
            from .mining import attach_mining_cases
            stream_cases = attach_mining_cases(self.manifest, mining, self.fitting_cases)
        self.stream = stream if stream is not None else IndexedBatchStream(
            self.manifest, stream_cases, stream_seed, workers=int(runtime.get("workers", 0)),
            prefetch=int(runtime.get("prefetch", 2)), pin_memory=self.device.type == "cuda", augment=True,
            include_privileged=stage != "student")
        self.output_dir = Path(config["output_root"]) / (f"student/seed_{self.seed}" if stage == "student" else f"bank/rotation_{rotation}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / f"{self.view}_progress.jsonl"
        self._pending_logs = []
        if stage == "projector":
            for teacher_view in ("full", "shared"):
                self.teachers[teacher_view], self.bank_bindings[teacher_view] = _load_frozen_teacher(
                    config, self.manifest, rotation, teacher_view, self.device, self.diagnostic)
        elif stage == "student" and not self.diagnostic and not self.method["segmentation_only"]:
            # Same-training-set monitoring cannot establish section-35 OOF skill.
            # Completion, provenance, and U-only exposure remain mandatory.
            # Student does not load Full-3C Teacher online. Mining keeps its
            # separately validated Full-Teacher provenance.
            for component in ("shared", "projector"):
                _component_checkpoint(config, self.manifest, 0, component, False)

    def _student_bank(self):
        if self.bank is None:
            self.bank = SharedBank(self.config, self.manifest, self.device, self.diagnostic)
            self.bank_bindings = self.bank.bindings
        return self.bank

    def _target(self, x, group, cues=None):
        from .core import fg_prob, projected_target
        from .networks import teacher_forward
        hnet, projector = self._student_bank().get(group)
        with torch.no_grad(), autocast(self.device):
            logits, features = teacher_forward(hnet, x)
        with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
            ph = fg_prob(logits)
            q, stats = projected_target(projector, features, ph, self.chunk_voxels, self.backend, cues=cues)
        del logits, features, ph
        return q.detach(), stats

    def step_batch(self, batch):
        """Commit exactly one optimizer update; an AMP overflow replays this sample.

        The stream has delivered one sample, but its cursor becomes checkpointable
        only after the update succeeds. Retries retain the reduced scaler, restore
        forward RNG/buffers, and never change the epoch, sample, or update budget.
        A persistent failure leaves the previous on-disk checkpoint authoritative.
        """
        require(not self._update_in_progress and not self._failed_update,
                "An uncommitted update failed; resume the last committed checkpoint")
        require(self.step == self.applied_steps, "Successful update counters differ")
        self._update_in_progress = True
        rng = capture_rng()
        sample_rng = self.sample_generator.get_state()
        buffers = {name: value.detach().clone() for name, value in self.network.named_buffers()}
        target_sum, target_count = self.target_sum, self.target_count
        try:
            for retry in range(17):
                stats = self._step_batch_attempt(batch)
                self.attempted_steps += 1
                if stats["optimizer_applied"]:
                    stats.update(amp_overflow_retries=retry, attempted_steps=self.attempted_steps,
                                 amp_overflow_count=self.amp_overflow_count)
                    return stats
                self.amp_overflow_count += 1
                restore_rng(rng)
                self.sample_generator.set_state(sample_rng)
                self.target_sum, self.target_count = target_sum, target_count
                with torch.no_grad():
                    for name, value in self.network.named_buffers():
                        value.copy_(buffers[name])
                require(retry < 16, "AMP overflow persisted after 16 same-sample retries; resume the last committed checkpoint")
        except BaseException:
            self._failed_update = True
            raise
        finally:
            self._update_in_progress = False

    def _step_batch_attempt(self, batch):
        from .core import (fg_prob, gather_features, kd_weight, protected_kl, sample_measure,
                           segmentation_loss, useful_residual)
        from .networks import select_view, teacher_forward
        require(self.step < self.budget, "The fixed training budget is complete")
        epoch = self.step // STEPS_PER_EPOCH
        if self.scheduler:
            self.scheduler.step(epoch)
        data = batch["data"]
        require(data.ndim == 5 and data.shape[0] == 1, "Scientific batch must be one 3D sample")
        require(self.diagnostic or tuple(data.shape[2:]) == (16, 512, 512),
                "Formal CRPD updates require the archived full patch")
        if self.stage == "student":
            require(data.shape[1] == 2, "Student loader must supply only T1/T2, with no T1c")
            x = data.to(self.device, non_blocking=True)
        else:
            require(data.shape[1] == 3, "Paired fitting requires ordered T1,T2,T1c")
            x = select_view(data, "shared").to(self.device, non_blocking=True)
        y = batch["y"].to(self.device, non_blocking=True).long()
        ids = batch["ids"].to(self.device, non_blocking=True).long()
        valid = batch["valid"].to(self.device, non_blocking=True).bool()
        require(tuple(y.shape) == (1, *x.shape[2:]) and ids.shape == y.shape and valid.shape == y.shape,
                "Image/GT/component/valid shapes differ")
        require(bool(valid.any()), "No valid supervised voxels")
        token = batch["case_token"]
        require(token in self.fitting_cases, "Sample is outside the locked fitting role")
        self.optimizer.zero_grad(set_to_none=True)
        stats = {"label_telemetry": batch.get("label_telemetry", {}),
                 "sampling_telemetry": batch.get("sampling_telemetry", {})}
        priority = {"rescue_priority": self.method["rescue_priority"],
                    "hard_priority": self.method["hard_priority"]}
        cues = None
        lam = (kd_weight(epoch) if self.stage == "student" and not self.method["segmentation_only"] else 0.0)
        if self.method["cues"] and (self.stage == "projector" or lam):
            from .cues import compute_cues
            require("cue_coverage" in batch, "Image-only cue coverage missing")
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                cues, cue_stats = compute_cues(x, batch["cue_coverage"].to(self.device),
                    ids=ids, y=y, rescue_ids=batch.get("rescue", torch.zeros_like(y, dtype=torch.bool)).to(self.device),
                    hard_ids=batch.get("hard_ids", torch.zeros_like(ids)).to(self.device), backend=self.backend)
            stats["cues"] = cue_stats
        if self.stage == "projector":
            z = select_view(data, "full").to(self.device, non_blocking=True)
            with torch.no_grad(), autocast(self.device):
                lf = self.teachers["full"](z)
                lf = lf[0] if isinstance(lf, (list, tuple)) else lf
                lh, h64 = teacher_forward(self.teachers["shared"], x)
            with torch.autocast(device_type=self.device.type, enabled=False):
                pf, ph = fg_prob(lf), fg_prob(lh)
                residual, useful = useful_residual(pf, ph, y)
                index = sample_measure(batch["y"], batch["ids"], batch["valid"], 8192, self.sample_generator,
                    rescue_ids=batch.get("rescue"), hard_ids=batch.get("hard_ids"), **priority)
                index = index.to(self.device)
                phi = gather_features(h64.detach(), ph, index)
                target = residual.reshape(-1)[index]
                selected_cues = (cues.movedim(1, -1).reshape(-1, 8)[index] if cues is not None else None)
                prediction = self.network(phi, selected_cues).reshape(-1)
                loss = (prediction - target).square().mean()
                self.target_sum += float(target.detach().double().sum().cpu())
                self.target_count += target.numel()
            del lf, lh, h64, pf, ph, residual, useful, phi, z
        else:
            q = None
            if lam:
                q, target_stats = self._target(x, batch["group_token"], cues)
                stats.update(target_stats)
            del cues
            with autocast(self.device):
                outputs = self.network(x)
            with torch.autocast(device_type=self.device.type, enabled=False):
                loss_seg = segmentation_loss(outputs, y, valid)
                finest = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                loss_kd = finest.float().sum() * 0.0
                if q is not None:
                    loss_kd, kd_stats = protected_kl(finest, q, y, ids, valid, self.backend,
                        rescue_ids=batch.get("rescue", torch.zeros_like(y, dtype=torch.bool)).to(self.device),
                        hard_ids=batch.get("hard_ids", torch.zeros_like(ids)).to(self.device), **priority)
                    stats.update(kd_stats)
                loss = loss_seg + lam * loss_kd
                stats.update(loss_seg=loss_seg.detach(), loss_kd=loss_kd.detach(), lambda_kd=lam)
        require(bool(torch.isfinite(loss)), "Nonfinite CRPD loss; state is not advanced")
        before_scale = self.scaler.get_scale()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0 if self.stage == "projector" else 12.0)
        finite_norm = bool(torch.isfinite(grad_norm))
        if not finite_norm:
            require(self.scaler.is_enabled(), "Nonfinite unscaled gradient")
            # Also handles an overflowing norm reduction with finite elements.
            # Skip before SGD can apply momentum/decay and reset the growth tracker.
            self.scaler.update(new_scale=before_scale * self.scaler.get_backoff_factor())
            scaler_state = self.scaler.state_dict()
            scaler_state["_growth_tracker"] = 0
            self.scaler.load_state_dict(scaler_state)
            applied = False
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            applied = self.scaler.get_scale() >= before_scale
        self.step += int(applied)
        self.applied_steps += int(applied)
        stats.update(loss=loss.detach(), grad_norm=grad_norm.detach(), step=self.step, epoch=epoch,
                     optimizer_applied=applied, sample_token=batch.get("sample_token", token))
        return stats

    def _path(self, final=False):
        if self.stage == "student":
            return self.output_dir / ("checkpoint_final.pth" if final else "checkpoint_latest.pth")
        return self.output_dir / f"{self.view}_{'final' if final else 'latest'}.pth"

    def save_checkpoint(self, path=None):
        path = self._path() if path is None else Path(path)
        require(not self._update_in_progress and not self._failed_update
                and self.step == self.applied_steps == self.stream.state_dict().get("step")
                and self.attempted_steps == self.step + self.amp_overflow_count,
                "Checkpoint requires a committed successful update and matching sample cursor")
        require(source_hashes() == self.source, "CRPD source changed during this process; checkpoint refused")
        if self.stage == "student" and self.step > 50 * STEPS_PER_EPOCH and not self.method["segmentation_only"]:
            self._student_bank()
        state = {"schema": "crpd-rescuecue-dataset498-combined3-training-v6-geometryA", "stage": self.stage, "rotation": self.rotation,
                 "data_policy": copy.deepcopy(self.manifest["data_policy"]),
                 "layout_binding": layout_binding(), "geometry_contract": geometry_contract(),
                 "view": self.view, "seed": self.seed, "diagnostic": self.diagnostic,
                 "method": self.method if self.stage != "teacher" else None,
                 "mining_binding": self.mining_binding, "initialization_sha256": self.initialization_sha256,
                 "completed": self.step == self.applied_steps == self.budget and not self.injected_network and self.probe_cases is None,
                 "probe_cases": self.probe_cases,
                 "injected_test_network": self.injected_network, "step": self.step,
                 "epoch": self.step // STEPS_PER_EPOCH, "applied_steps": self.applied_steps,
                 "iteration_counting": "successful_optimizer_steps; AMP overflow retries same sample",
                 "attempted_steps": self.attempted_steps, "amp_overflow_count": self.amp_overflow_count,
                 "network_weights": cpu_tree(self.network.state_dict()),
                 "optimizer_state": cpu_tree(self.optimizer.state_dict()),
                 "scaler_state": self.scaler.state_dict(),
                 "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
                 "rng_state": capture_rng(), "sample_generator": self.sample_generator.get_state(),
                 "stream_state": self.stream.state_dict(), "plans": self.plans,
                 "plans_sha256": PLANS_SHA256, "manifest_sha256": json_hash(self.manifest),
                 "source_hashes": self.source, "runtime": self.runtime,
                 "objective_backend": self.backend, "chunk_voxels": self.chunk_voxels,
                 "recipe": self.recipe, "bank_bindings": self.bank_bindings,
                 "fitting_cases": self.fitting_cases, "pretraining": "none",
                 "projector_target_sum": self.target_sum, "projector_target_count": self.target_count,
                 "projector_constant": self.target_sum / self.target_count if self.target_count else 0.0,
                 "trainer_name": "nnUNetTrainer_CRPD_RescueCuePretrained12KFull3C_20260923",
                 "init_args": {"plans": self.plans, "configuration": "3d_fullres", "fold": 0,
                               "dataset_json": {"channel_names": {str(i): c for i, c in enumerate(CHANNELS.get(self.view, CHANNELS["student"]))},
                                                "labels": {"background": 0, "tumor": 1}, "file_ending": ".nii.gz"}}}
        if self.source_migrations:
            state["source_migrations"] = copy.deepcopy(self.source_migrations)
        state["empty_valid_policy"] = {"name": "same_case_same_foreground_request_deterministic_crop_augmentation_retry_v1",
                                       "max_retries": 64, "successful_updates_only": True}
        atomic_torch_save(path, state)
        return path

    def load_checkpoint(self, path):
        state = load_state(path)
        from .contract import require_artifact_sources
        migration = require_artifact_sources(state.get("source_hashes"), path, "checkpoint")
        require(migration is None, "Dataset498 v6 geometryA cannot resume a historical source migration")
        if state.get("source_hashes") == self.source:
            expected_policy = {"name": "same_case_same_foreground_request_deterministic_crop_augmentation_retry_v1",
                               "max_retries": 64, "successful_updates_only": True}
            require(state.get("empty_valid_policy") == expected_policy, "Checkpoint empty-valid sampling policy changed")
            expected_keys = set(self.source_migrations)
            require(set(state.get("source_migrations", {})) == expected_keys,
                    "Checkpoint stage-specific source migration lineage changed")
        require(state.get("source_migrations", {}) == self.source_migrations,
                "Checkpoint component-index migration lineage changed")
        require(state.get("schema") == "crpd-rescuecue-dataset498-combined3-training-v6-geometryA", "Not a Dataset498 v6 geometryA training-resume checkpoint")
        for key, expected in (("stage", self.stage), ("rotation", self.rotation), ("view", self.view),
                              ("seed", self.seed), ("diagnostic", self.diagnostic), ("recipe", self.recipe),
                              ("data_policy", self.manifest["data_policy"]), ("layout_binding", layout_binding()),
                              ("geometry_contract", geometry_contract()),
                              ("probe_cases", self.probe_cases),
                              ("manifest_sha256", json_hash(self.manifest)), ("plans_sha256", PLANS_SHA256),
                              ("runtime", self.runtime),
                              ("fitting_cases", self.fitting_cases), ("injected_test_network", self.injected_network)):
            require(state.get(key) == expected, f"Resume binding changed: {key}")
        require(state.get("method") == (self.method if self.stage != "teacher" else None)
                and state.get("mining_binding") == self.mining_binding
                and state.get("initialization_sha256") == self.initialization_sha256,
                "Resume method/mining/initialization binding changed")
        require(state.get("objective_backend") == self.backend and state.get("chunk_voxels") == self.chunk_voxels,
                "Resume kernel backend/chunk changed; keep the original replay configuration")
        step = state.get("step")
        require(type(step) is int and 0 <= step <= self.budget and state.get("epoch") == step // STEPS_PER_EPOCH,
                "Invalid resume step/epoch")
        require(type(state.get("applied_steps")) is int and state["applied_steps"] == step
                and state.get("iteration_counting") == "successful_optimizer_steps; AMP overflow retries same sample",
                "Invalid successful applied-step count/contract")
        require(type(state.get("amp_overflow_count")) is int and state["amp_overflow_count"] >= 0
                and type(state.get("attempted_steps")) is int
                and state["attempted_steps"] == step + state["amp_overflow_count"],
                "Invalid AMP attempt/overflow accounting")
        validate_plans(state["plans"])
        validate_rng(state["rng_state"])
        torch.Generator().set_state(state["sample_generator"])
        _validate_weights(self.network, state["network_weights"])
        incoming = state["optimizer_state"]
        expected = self.optimizer.state_dict()
        require(len(incoming.get("param_groups", [])) == len(expected["param_groups"]), "Optimizer group count differs")
        for a, b in zip(incoming["param_groups"], expected["param_groups"]):
            require(a["params"] == b["params"], "Optimizer parameter ownership/order changed")
            require(all(a.get(k) == b[k] for k in b if k not in ("lr", "params")), "Optimizer recipe changed")
        parameter_map = {key: parameter for saved_group, live_group in zip(incoming["param_groups"], self.optimizer.param_groups)
                         for key, parameter in zip(saved_group["params"], live_group["params"])}
        require(set(incoming.get("state", {})) <= set(parameter_map), "Unknown optimizer parameter state")
        for key, values in incoming.get("state", {}).items():
            for name, value in values.items():
                if torch.is_tensor(value):
                    require(bool(torch.isfinite(value).all()) and
                            (value.numel() == 1 if name == "step" else value.shape == parameter_map[key].shape),
                            f"Invalid optimizer tensor: {name}")
        if state["bank_bindings"]:
            if self.stage == "student":
                self._student_bank()
            require(state["bank_bindings"] == self.bank_bindings, "Resume bank checkpoints changed")
        if self.scheduler:
            require(state["scheduler_state"]["epoch"] == max(0, (step - 1) // STEPS_PER_EPOCH),
                    "Scheduler is inconsistent with the last consumed update")
        require(self.scaler.is_enabled() == bool(state["scaler_state"]), "AMP scaler mode changed")
        require(state["stream_state"].get("step") == step, "Sample cursor differs from the committed update")
        self.stream.load_state_dict(state["stream_state"])
        self.network.load_state_dict(state["network_weights"], strict=True)
        self.optimizer.load_state_dict(incoming)
        self.scaler.load_state_dict(state["scaler_state"])
        if self.scheduler:
            self.scheduler.load_state_dict(state["scheduler_state"])
        self.sample_generator.set_state(state["sample_generator"])
        self.step, self.applied_steps = step, state["applied_steps"]
        self.attempted_steps, self.amp_overflow_count = state["attempted_steps"], state["amp_overflow_count"]
        self.target_sum, self.target_count = state["projector_target_sum"], state["projector_target_count"]
        restore_rng(state["rng_state"])
        self._failed_update = False

    def _flush_log(self):
        if not self._pending_logs:
            return
        import json
        def serial(value):
            if torch.is_tensor(value):
                value = value.detach().cpu()
                if value.numel() == 1:
                    item = value.item()
                    return None if isinstance(item, float) and not math.isfinite(item) else item
                return value.tolist()
            if isinstance(value, dict):
                return {k: serial(v) for k, v in value.items()}
            return value
        with self.log_path.open("a", encoding="utf-8") as stream:
            for record in self._pending_logs:
                stream.write(json.dumps(serial(record), allow_nan=False) + "\n")
        self._pending_logs.clear()

    def run(self, max_steps=None, resume=None):
        require(max_steps is None or self.diagnostic, "A shortened run must be explicitly diagnostic")
        require(max_steps is None or int(max_steps) > 0, "max_steps must be positive")
        if resume is None:
            # Re-entering a stage resumes its own committed state. Never silently restart it.
            resume = next((p for p in (self._path(final=True), self._path()) if p.is_file()), None)
        if resume:
            self.load_checkpoint(resume)
        stop = self.budget if max_steps is None else min(self.budget, self.step + int(max_steps))
        started = time.perf_counter()
        stop_requested = False
        old_handler = None
        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True
        if threading.current_thread() is threading.main_thread():
            old_handler = signal.signal(signal.SIGINT, request_stop)
        try:
            while self.step < stop:
                batch = next(self.stream)
                record = self.step_batch(batch)
                self._pending_logs.append(record)
                if self.step % 25 == 0 or self.step == stop:
                    self._flush_log()
                    print(f"CRPD {self.stage}/{self.rotation}/{self.view}: {self.step}/{self.budget} successful updates", flush=True)
                if self.step % STEPS_PER_EPOCH == 0:
                    self.save_checkpoint()
                if stop_requested:
                    break
            checkpoint = self.save_checkpoint(self._path(final=self.step == self.budget))
            self._flush_log()
            if self.stage in ("teacher", "projector") and self.probe_cases is None:
                register_component(self.config, self.manifest, self.rotation, self.view, checkpoint, self.diagnostic)
            summary = {"stage": self.stage, "rotation": self.rotation, "view": self.view,
                       "diagnostic": self.diagnostic, "checkpoint": str(checkpoint), "step": self.step,
                       "applied_steps": self.applied_steps, "seconds": time.perf_counter() - started,
                       "attempted_steps": self.attempted_steps, "amp_overflow_count": self.amp_overflow_count,
                       "completed": self.step == self.applied_steps == self.budget and not self.injected_network and self.probe_cases is None,
                       "interrupted": stop_requested,
                       "plans_sha256": PLANS_SHA256}
            atomic_json(self.output_dir / f"{self.view}_run_summary.json", summary)
            return summary
        finally:
            if old_handler is not None:
                signal.signal(signal.SIGINT, old_handler)
            self.stream.close()


def register_component(config, manifest, rotation, view, path, diagnostic):
    root = Path(config["output_root"])
    bank_path = root / "bank.json"
    bank = read_json(bank_path) if bank_path.is_file() else {
        "schema": "crpd-rescuecue-dataset498-combined3-bank-v6-geometryA", "plans_sha256": PLANS_SHA256, "manifest_sha256": json_hash(manifest),
        "data_policy": copy.deepcopy(manifest["data_policy"]), "diagnostic": bool(diagnostic), "rotations": {}}
    require(rotation == 0 and bank.get("data_policy") == manifest["data_policy"],
            "Cannot register another rotation or data policy in the single bank")
    require(bank["manifest_sha256"] == json_hash(manifest) and bank["diagnostic"] == bool(diagnostic),
            "Cannot mix diagnostic/formal banks or different role manifests")
    bank["rotations"].setdefault(str(rotation), {})[view] = {
        "path": str(Path(path).resolve().relative_to(root.resolve())), "sha256": file_sha(path)}
    atomic_json(bank_path, bank)
