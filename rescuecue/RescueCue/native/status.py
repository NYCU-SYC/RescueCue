"""Wall-clock heartbeat independent of epochs, dataloader, Torch and RNG."""
from __future__ import annotations

import copy
import datetime
import os
import threading
import uuid
from pathlib import Path

from .commit import atomic_json, require


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class RunStatus:
    def __init__(self, output_dir, *, arm, seed, mode, argv, config_path, output_root, source_root,
                 interval_seconds=15):
        require(interval_seconds > 0, 'Heartbeat interval must be positive')
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock, self.stop_event = threading.Lock(), threading.Event()
        self.launch = dict(schema='rescuecue-native-launch-v1', arm=arm, seed=seed, mode=mode,
            argv=list(argv), pid=os.getpid(), run_id=str(uuid.uuid4()), started_utc=utcnow(),
            config_path=str(config_path), output_root=str(output_root), source_root=str(source_root),
            trainer_name='nnUNetTrainer_RescueCueDataset498NativeEpochV1', runner_kind='nnunet_native_epoch',
            binding_status='pending_imports')
        self.state = dict(self.launch, schema='rescuecue-native-run-status-v1', status='running', stage='imports',
                          successful_updates=0, epoch_completed=0, iteration_in_epoch=0,
                          last_successful_update_utc=None)
        atomic_json(self.root / 'native_launch_receipt.json', self.launch)
        self._publish_locked()
        self.interval = interval_seconds
        self.thread = threading.Thread(target=self._heartbeat, name='native-heartbeat', daemon=True)
        self.thread.start()

    def _publish_locked(self):
        self.state['heartbeat_utc'] = utcnow()
        atomic_json(self.root / 'native_run_status.json', self.state)

    def _heartbeat(self):
        while not self.stop_event.wait(self.interval):
            try:
                with self.lock:
                    self._publish_locked()
            except BaseException as error:
                # No training exception may be hidden behind a healthy status.
                # Main-thread updates fail closed on the recorded I/O failure.
                self.error = error
                return

    def bind(self, **bindings):
        with self.lock:
            self.launch.update(bindings, binding_status='bound')
            self.state.update(bindings, binding_status='bound')
            atomic_json(self.root / 'native_launch_receipt.json', self.launch)
            self._publish_locked()

    def update(self, publish=True, **fields):
        require(not hasattr(self, 'error'), 'Heartbeat publishing failed; training status is not trustworthy')
        with self.lock:
            self.state.update(copy.deepcopy(fields))
            if publish: self._publish_locked()

    def close(self, status=None, **fields):
        self.stop_event.set()
        self.thread.join(timeout=max(1.0, self.interval))
        if status is not None:
            self.update(status=status, **fields)
