"""Native nnU-Net epoch/callback adapter; exact V6 objective remains hybrid.

run_training, validation_step, validation aggregation, train aggregation and
nnUNetLogger are inherited unchanged. StageRunner.run is NEVER called. Reusing
the source-bound V6 step_batch preserves the arm-specific objective, sampler,
same-sample AMP retry, optimizer and successful-update semantics.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from .validation_loader import nnUNetDataLoader3D
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from .. import contract as c, data, training as t
from .commit import publish_receipt, require, sha256, validate_receipt, validation_history, atomic_json
from .status import utcnow


class NativeEpochBoundaryStop(RuntimeError):
    """Only raised after an immutable epoch checkpoint and receipt commit."""


def primitive_logging(value):
    """Keep weights_only checkpoint loading compatible with numpy metrics."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: primitive_logging(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [primitive_logging(v) for v in value]
    return value


def native_sources():
    here = Path(__file__).resolve().parent
    sources = {p.name: sha256(p) for p in sorted(here.glob("*.py"))}
    nnunet_root = c.nnunet_root()
    for name in ('training/dataloading/base_data_loader.py',
                 'training/logging/nnunet_logger.py', 'utilities/collate_outputs.py',
                 'utilities/label_handling/label_handling.py'):
        sources['upstream/' + name] = sha256(nnunet_root / name)
    return sources


class PreparedValidationDataset:
    """Read-only V-only adapter for the stock nnUNetDataLoader3D.

    Prepared invalid voxels use the monitoring-only ignore label 2. Padding is
    stock nnU-Net padding (-1, mapped to background by stock val transforms).
    Location inventories are deterministic and consume no training RNG.
    """
    def __init__(self, manifest):
        selected = sorted(case['case_token'] for case in manifest['cases'] if case['split'] == 'V')
        require(selected, 'No V cases: never substitute U/monitor or T')
        self.cases = {case['case_token']: case for case in data._case_lookup(manifest, selected)}
        require(all(case['split'] == 'V' for case in self.cases.values()), 'V-only dataset violated')

    def keys(self):
        return self.cases.keys()

    @staticmethod
    def _locations(mask):
        indices = np.flatnonzero(mask)
        if len(indices) > 10000:
            indices = indices[np.linspace(0, len(indices) - 1, 10000, dtype=np.int64)]
        coords = np.array(np.unravel_index(indices, mask.shape)).T
        return np.concatenate((np.zeros((len(coords), 1), dtype=np.int64), coords), axis=1)

    def load_case(self, token):
        require(token in self.cases, 'Validation selected a non-V token')
        image, y, _, valid, _, _ = data._load_case(self.cases[token])
        valid = valid | (y > 0)  # same positive-preservation rule as V6 materialization
        seg = np.where(valid, y, 2).astype(np.int16)[None]
        # Only two observable channels cross the validation network boundary.
        # A channel-only slice of the real combined3 input is STILL a lazy
        # _Combined3LogicalView. Its four-axis indexing API materializes only
        # the selected physical channels; np.asarray(lazy_view) is invalid.
        image = np.asarray(image[(slice(0, 2), slice(None), slice(None), slice(None))], dtype=np.float32)
        require(image.shape[0] == 2, 'Validation requires Student T1/T2 only')
        locations = {1: self._locations((y > 0) & valid),
                     (0, 1): self._locations(valid)}
        return image, seg, dict(class_locations=locations)


class nnUNetTrainer_RescueCueDataset498NativeEpochV1(nnUNetTrainer):
    """Configure via attach_native after the unchanged base constructor."""
    def attach_native(self, config, arm, resume_receipt=None, run_status=None, admission_reuse=None):
        require(not self.was_initialized and arm == c.METHOD_NAME, 'Invalid native attachment')
        self.native_config, self.native_arm = copy.deepcopy(config), arm
        self.native_resume_receipt = resume_receipt
        self.native_run_status, self.native_admission_reuse = run_status, copy.deepcopy(admission_reuse)
        self.native_source_binding = native_sources()
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 500, 250, 50
        self.initial_lr, self.weight_decay, self.oversample_foreground_percent = 0.0005, 3e-5, 0.7
        self.save_every = 1
        self.native_validation_rng = None
        self.native_training_rng = None
        self.native_engine = None
        self.output_folder = str(Path(config['output_root']) / 'student' / 'seed_17')
        self.output_folder_base = str(Path(config['output_root']))
        self.log_file = str(Path(self.output_folder) / 'native_training_log.txt')
        Path(self.output_folder).mkdir(parents=True, exist_ok=True)
        return self

    def _status(self, **fields):
        status = getattr(self, 'native_run_status', None)
        if status is not None:
            status.update(**fields)

    def initialize(self):
        require(hasattr(self, 'native_config'), 'Use run_native.py: unbound native trainer refused')
        if self.was_initialized:
            return
        require(not self.is_ddp and not self.disable_checkpointing, 'One GPU and committed checkpointing required')
        self._status(stage='student_initialization')
        self.native_engine = t.StageRunner(self.native_config, stage='student', seed=17, device=str(self.device))
        engine = self.native_engine
        require(engine.step == 0 and engine.budget == 125000, 'Fresh 125000-update Student required')
        require(engine.method == c.method_config(self.native_config), 'Engine method binding differs')
        # Bind artifacts from epoch one, without constructing frozen networks
        # earlier than the original warmup schedule (and without RNG draws).
        state = t.capture_rng()
        try:
            for component in ('shared', 'projector'):
                _, record = t._component_checkpoint(engine.config, engine.manifest, 0, component, False)
                engine.bank_bindings['0/' + component] = record
        finally:
            t.restore_rng(state)
        self.network, self.optimizer, self.lr_scheduler, self.grad_scaler = (
            engine.network, engine.optimizer, engine.scheduler, engine.scaler)
        self.num_input_channels = 2
        self.loss = self._build_loss()
        self.was_initialized = True
        if self.native_resume_receipt is not None:
            self.load_checkpoint(self.native_resume_receipt)

    def get_dataloaders(self):
        if not self.was_initialized:
            self.initialize()
        # All validation constructors run inside an isolated RNG window too.
        state = t.capture_rng()
        try:
            self._status(stage='validation_input_admission')
            t.seed_everything(170061106)
            dataset = PreparedValidationDataset(self.native_engine.manifest)
            transforms = self.get_validation_transforms(self._get_deep_supervision_scales(),
                is_cascaded=False, foreground_labels=self.label_manager.foreground_labels,
                regions=None, ignore_label=self.label_manager.ignore_label)
            patch = tuple(self.configuration_manager.patch_size)
            require(patch == (16, 512, 512), 'Archived full Student patch changed')
            validation = nnUNetDataLoader3D(dataset, 1, patch, patch, self.label_manager,
                oversample_foreground_percent=0.33, probabilistic_oversampling=False, transforms=transforms)
            self.native_validation_rng = t.capture_rng() if self.native_validation_rng is None else self.native_validation_rng
            self.native_validation_tokens = sorted(dataset.keys())
        finally:
            t.restore_rng(state)
        return self.native_engine.stream, validation

    def on_train_start(self):
        # Stock on_train_start assumes a conventional nnUNetDataset filesystem
        # and unpacks it; never unpack or mutate the prepared frozen manifest.
        if not self.was_initialized:
            self.initialize()
        self.dataloader_train, self.dataloader_val = self.get_dataloaders()
        self.set_deep_supervision_enabled(True)
        require(self.native_engine.step == self.current_epoch * 250, 'Epoch/update boundary differs')
        c.atomic_json(Path(self.output_folder_base) / 'plans.json', self.native_engine.plans)
        c.atomic_json(Path(self.output_folder_base) / 'dataset.json',
            dict(channel_names={'0': 'T1', '1': 'T2'}, labels={'background': 0, 'tumor': 1}, file_ending='.nii.gz'))
        self.print_to_log_file('NATIVE_EPOCH_V1 inherited nnUNetTrainer.run_training; V6 hybrid objective; seed17')
        self._status(stage='training_ready', successful_updates=self.native_engine.step,
                     epoch_completed=self.current_epoch, iteration_in_epoch=0)

    def on_train_epoch_start(self):
        require(self.native_engine.step == self.current_epoch * 250, 'Uncommitted/mismatched epoch start')
        super().on_train_epoch_start()
        self._status(stage='training_ready', iteration_in_epoch=0)

    def train_step(self, batch):
        require(self.network is self.native_engine.network and self.optimizer is self.native_engine.optimizer,
                'Native and objective engine ownership differ')
        result = self.native_engine.step_batch(batch)
        require(result['optimizer_applied'] and self.native_engine.step == self.native_engine.applied_steps,
                'Native iteration must commit one successful optimizer update')
        require((self.current_epoch * 250) < self.native_engine.step <= ((self.current_epoch + 1) * 250),
                'Native epoch successful-update budget violated')
        # Preserve objective telemetry, but aggregate loss with stock callback.
        self.native_engine._pending_logs.append(t.cpu_tree(result))
        step = self.native_engine.step
        self._status(stage='optimizer_updates', successful_updates=step,
                     iteration_in_epoch=step - self.current_epoch * 250,
                     last_successful_update_utc=utcnow(), publish=(step == 1 or step % 25 == 0))
        return {'loss': result['loss'].detach().cpu().numpy()}

    def on_validation_epoch_start(self):
        self._status(stage='validation')
        require(self.native_training_rng is None, 'Nested validation isolation')
        self.native_training_rng = t.capture_rng()
        self.native_training_buffers = {k: v.detach().clone() for k, v in self.network.named_buffers()}
        self.native_training_sample_rng = self.native_engine.sample_generator.get_state().clone()
        self.native_training_cursor = copy.deepcopy(self.native_engine.stream.state_dict())
        t.restore_rng(self.native_validation_rng)
        super().on_validation_epoch_start()

    def on_validation_epoch_end(self, val_outputs):
        try:
            super().on_validation_epoch_end(val_outputs)
            self.native_validation_rng = t.capture_rng()
            require(self.native_engine.stream.state_dict() == self.native_training_cursor,
                    'Validation consumed a training sample')
            require(torch.equal(self.native_engine.sample_generator.get_state(), self.native_training_sample_rng),
                    'Validation consumed objective sample RNG')
            require(all(torch.equal(value, self.native_training_buffers[name]) for name, value in self.network.named_buffers()),
                    'Validation mutated model buffers')
        finally:
            t.restore_rng(self.native_training_rng)
            self.native_training_rng = None

    def _native_state(self, checkpoint_role):
        epoch = self.native_engine.step // 250
        return dict(schema='rescuecue-native-runner-training-v1', arm=self.native_arm, seed=17,
            trainer_name=self.__class__.__name__, runner_kind='nnunet_native_epoch',
            objective_engine='v6_stage_step_hybrid', epoch_completed=epoch,
            checkpoint_role=checkpoint_role, native_source_hashes=self.native_source_binding,
            admission_reuse=copy.deepcopy(getattr(self, 'native_admission_reuse', None)),
            logging=primitive_logging(self.logger.get_checkpoint()), best_ema=float(self._best_ema) if self._best_ema is not None else None,
            validation_rng=t.cpu_tree(self.native_validation_rng),
            validation_scope='V_random50_patch_pseudo_dice', validation_tokens=self.native_validation_tokens)

    def save_checkpoint(self, filename):
        require(native_sources() == self.native_source_binding, 'Native source changed during run')
        engine = self.native_engine
        require(engine.step % 250 == 0 and self.native_training_rng is None, 'Checkpoint outside committed epoch boundary')
        path = Path(filename)
        role = 'monitor_only' if path.name == 'checkpoint_best.pth' else 'epoch_boundary_training_resume'
        engine.save_checkpoint(path)
        state = t.load_state(path)
        state['native_runner'] = self._native_state(role)
        c.atomic_torch_save(path, state)

    def load_checkpoint(self, filename_or_checkpoint):
        # Deliberately accepts only the authoritative receipt, never old V6,
        # bare best/latest files, arbitrary dicts, or a different release.
        receipt_path = Path(filename_or_checkpoint)
        require(receipt_path.name == 'native_epoch_committed.json', 'Resume requires native committed receipt')
        require(receipt_path.resolve().parent == Path(self.output_folder).resolve(), 'Resume output root differs')
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        path = validate_receipt(receipt, self.output_folder)
        state = t.load_state(path)
        native = state.get('native_runner', {})
        require(native.get('schema') == 'rescuecue-native-runner-training-v1' and
                native.get('native_source_hashes') == self.native_source_binding and
                native.get('arm') == self.native_arm and native.get('seed') == 17 and
                native.get('checkpoint_role') == 'epoch_boundary_training_resume', 'Wrong native checkpoint binding')
        require(state['step'] == receipt['successful_updates'] and native['epoch_completed'] == receipt['epoch_completed'],
                'Receipt/checkpoint boundary differs')
        require(receipt.get('native_source_hashes') == native['native_source_hashes'],
                'Receipt/checkpoint native sources differ')
        require(native.get('admission_reuse') == getattr(self, 'native_admission_reuse', None),
                'Own-version resume admission-reuse provenance differs')
        for key in ('source_hashes', 'manifest_sha256', 'bank_bindings', 'mining_binding'):
            require(receipt.get(key) == state.get(key), 'Receipt/checkpoint binding differs: ' + key)
        history = validation_history(native['logging'], receipt['epoch_completed'])
        require(history == receipt['validation_history'], 'Receipt/checkpoint history differs')
        self.native_engine.load_checkpoint(path)
        self.logger.load_checkpoint(native['logging'])
        self._best_ema = native['best_ema']
        self.current_epoch = receipt['epoch_completed']
        self.native_validation_rng = native['validation_rng']
        self.native_validation_tokens = native['validation_tokens']
        require(self.current_epoch < 500, 'Completed native run cannot be resumed for more updates')

    def on_epoch_end(self):
        self._status(stage='epoch_checkpoint_commit')
        require(self.native_engine.step == (self.current_epoch + 1) * 250, 'Epoch is not 250 successful updates')
        # Keep native periodic/best checkpoint selection and increment exactly.
        rng = t.capture_rng()
        try:
            super().on_epoch_end()
        finally:
            t.restore_rng(rng)
        epoch = self.current_epoch
        engine = self.native_engine
        history = validation_history(self.logger.my_fantastic_logging, epoch)
        checkpoint = Path(self.output_folder) / 'epochs' / f'epoch_{epoch:06d}.pth'
        require(not checkpoint.exists(), 'Immutable epoch generation already exists; investigate orphan, do not overwrite')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        self.save_checkpoint(checkpoint)
        metadata = dict(arm=self.native_arm, seed=17, trainer_name=self.__class__.__name__,
            runner_kind='nnunet_native_epoch', objective_engine='v6_stage_step_hybrid', epoch_completed=epoch,
            successful_updates=engine.step, validation_scope='V_random50_patch_pseudo_dice',
            validation_history=history, checkpoint_role='epoch_boundary_training_resume',
            formal_export_policy='fixed_final_125000_successful_updates_only', best_checkpoint_role='monitor_only',
            source_hashes=engine.source, native_source_hashes=self.native_source_binding,
            manifest_sha256=c.json_hash(engine.manifest), bank_bindings=engine.bank_bindings,
            mining_binding=engine.mining_binding,
            admission_reuse=getattr(self, 'native_admission_reuse', None),
            last_epoch_seconds=float(self.logger.my_fantastic_logging['epoch_end_timestamps'][-1] -
                                     self.logger.my_fantastic_logging['epoch_start_timestamps'][-1]),
            validation_sampling=dict(loader='stock_nnUNetDataLoader3D', iterations=50, batch_size=1,
                augment=False, oversample_foreground_percent=0.33, probabilistic_oversampling=False,
                effective_forced_fg_batch1=False, invalid_voxel_ignore_label=2,
                rng_policy='persistent_isolated_validation_rng', tokens=self.native_validation_tokens))
        publish_receipt(self.output_folder, metadata, checkpoint)
        self._status(stage='epoch_checkpoint_commit', epoch_completed=epoch,
                     successful_updates=engine.step, iteration_in_epoch=0)
        engine._flush_log()
        if epoch < 500 and (Path(self.output_folder) / 'STOP_AFTER_EPOCH').exists():
            raise NativeEpochBoundaryStop(f'Stopped after committed epoch {epoch}; remove sentinel before own-version resume')

    def on_train_end(self):
        require(self.current_epoch == 500 and self.native_engine.step == 125000,
                'No final checkpoint/export for a shortened run')
        self.save_checkpoint(Path(self.output_folder) / 'checkpoint_final.pth')
        receipt_path = Path(self.output_folder) / 'native_epoch_committed.json'
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        validate_receipt(receipt, self.output_folder)
        final_path = Path(self.output_folder) / 'checkpoint_final.pth'
        completion = dict(schema='rescuecue-native-training-completed-v1', arm=self.native_arm, seed=17,
            trainer_name=self.__class__.__name__, runner_kind='nnunet_native_epoch',
            epoch_completed=500, successful_updates=125000, completed_utc=utcnow(),
            committed_receipt_sha256=sha256(receipt_path), generation_checkpoint=receipt['checkpoint'],
            native_source_hashes=self.native_source_binding, formal_export_status='not_exported',
            final_checkpoint=dict(relative_path='checkpoint_final.pth', sha256=sha256(final_path), bytes=final_path.stat().st_size))
        atomic_json(Path(self.output_folder) / 'native_training_completed.json', completion)
        self._status(stage='epoch_checkpoint_commit', status='completed', epoch_completed=500,
                     successful_updates=125000, iteration_in_epoch=0)
        self.native_engine.stream.close()
        self.print_to_log_file('Training done: fixed-final 500 epochs / 125000 successful updates; best remains monitor-only')
