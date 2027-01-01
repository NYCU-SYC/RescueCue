"""Small dependency-free, authoritative epoch commit protocol.

Checkpoint generations are immutable. Only the receipt is atomically replaced;
this is deliberately NOT described as a two-file atomic transaction. Orphaned
generations are safe, but never count as committed progress.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from ..contract import METHOD_NAME

SCHEMA = 'rescuecue-native-epoch-committed-v1'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validation_history(logging, epoch):
    dice, ema = logging['mean_fg_dice'], logging['ema_fg_dice']
    require(len(dice) == len(ema) == epoch, 'Incomplete or excess native validation history')
    result = []
    best = -math.inf
    for index, (d, e) in enumerate(zip(dice, ema), 1):
        d, e = float(d), float(e)
        require(math.isfinite(d) and math.isfinite(e), 'Nonfinite validation metric: commit refused')
        expected = d if index == 1 else float(ema[index - 2]) * 0.9 + d * 0.1
        # nnUNetLogger may receive numpy.float32 Dice; NumPy scalar arithmetic
        # rounds before serialization. Preserve the native values, allowing
        # only their floating-point precision (not a different EMA policy).
        require(math.isclose(e, expected, rel_tol=1e-6, abs_tol=1e-6), 'Not nnUNetLogger EMA')
        best = max(best, e)
        result.append(dict(epoch=index, validation_dice=d, ema_dice=e, best_ema_dice=best))
    return result


def validate_receipt(value, output_dir, *, verify_checkpoint=True):
    require(value.get('schema') == SCHEMA, 'Not a native epoch commit')
    require(value.get('arm') == METHOD_NAME and value.get('seed') == 17,
            'Wrong native arm/seed')
    epoch = value.get('epoch_completed')
    require(type(epoch) is int and 1 <= epoch <= 500, 'Invalid committed epoch')
    require(value.get('successful_updates') == epoch * 250, 'Epoch/update mismatch')
    require(value.get('runner_kind') == 'nnunet_native_epoch' and
            value.get('validation_scope') == 'V_random50_patch_pseudo_dice', 'Wrong runner/validation scope')
    history = value.get('validation_history')
    require(isinstance(history, list) and len(history) == epoch and
            [h.get('epoch') for h in history] == list(range(1, epoch + 1)), 'History must start at epoch one')
    expected_history = validation_history(dict(mean_fg_dice=[h['validation_dice'] for h in history],
                                             ema_fg_dice=[h['ema_dice'] for h in history]), epoch)
    require(history == expected_history, 'Invalid running-best history')
    root = Path(output_dir).resolve()
    record = value['checkpoint']
    checkpoint = (root / record['relative_path']).resolve()
    require(checkpoint.is_relative_to(root) and checkpoint.parent == root / 'epochs', 'Unsafe checkpoint pointer')
    require(checkpoint.name == f'epoch_{epoch:06d}.pth', 'Checkpoint generation/epoch mismatch')
    if verify_checkpoint:
        require(checkpoint.is_file() and checkpoint.stat().st_size == record['bytes'] and
                sha256(checkpoint) == record['sha256'], 'Committed checkpoint missing or changed')
    return checkpoint


def publish_receipt(output_dir, metadata, checkpoint):
    root, checkpoint = Path(output_dir).resolve(), Path(checkpoint).resolve()
    require(checkpoint.is_file(), 'Generation must exist before receipt publication')
    receipt = dict(metadata, schema=SCHEMA, checkpoint=dict(relative_path=checkpoint.relative_to(root).as_posix(),
                   bytes=checkpoint.stat().st_size, sha256=sha256(checkpoint)))
    validate_receipt(receipt, root)
    path = root / 'native_epoch_committed.json'
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
        validate_receipt(prior, root)
        require(receipt['epoch_completed'] == prior['epoch_completed'] + 1, 'Commit must advance exactly one epoch')
        require(receipt['validation_history'][:-1] == prior['validation_history'], 'Committed history was rewritten')
    else:
        require(receipt['epoch_completed'] == 1, 'First commit must be epoch one')
    atomic_json(path, receipt)
    return receipt
