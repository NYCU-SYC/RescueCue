"""Train or export the RescueCue Student using native nnU-Net epochs."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

from ..contract import METHOD_NAME
from .commit import require, validate_receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='RescueCue inputs and preparation directory')
    parser.set_defaults(arm=METHOD_NAME, seed=17)
    parser.add_argument('--mode', choices=('check', 'formal', 'export'), default='check')
    parser.add_argument('--output-root', required=True, help='Separate output directory for the Student')
    parser.add_argument('--resume-receipt', help='Only this version native_epoch_committed.json is accepted')
    parser.add_argument('--min-free-gib', type=float, default=20.0,
                        help='Admission floor only; not a proof that full training fits')
    parser.add_argument('--export-output', help='New sanitized fixed-final export path (export mode only)')
    args = parser.parse_args(argv)
    args.source_root = Path(__file__).resolve().parents[1]
    from .. import contract as c
    original = c.load_config(args.config)
    output = Path(args.output_root).resolve()
    roots = [args.source_root, Path(original['output_root']).resolve()]
    if original.get('raw_root'):
        roots.append(Path(original['raw_root']).resolve())
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output) for root in roots),
            'Student output must not overlap the code, raw inputs, or prepared data')
    status = None
    if args.mode == 'formal':
        if not args.resume_receipt:
            require(not output.exists() or not any(output.iterdir()), 'Fresh run requires empty new output before launch receipt')
        from .status import RunStatus
        status = RunStatus(output / 'student' / 'seed_17', arm=args.arm, seed=args.seed, mode=args.mode,
            argv=[sys.executable] + sys.argv, config_path=str(Path(args.config).resolve()),
            output_root=str(output), source_root=str(Path(args.source_root).resolve()))
    try:
        return _execute(args, original, status)
    except BaseException as error:
        if status:
            status.close(status='failed', failure_type=type(error).__name__, failure=str(error))
        raise
    finally:
        if status: status.close()


def _execute(args, original, status=None):
    source, output = Path(args.source_root).resolve(), Path(args.output_root).resolve()
    require(args.min_free_gib > 0, 'Positive GPU free-memory admission threshold required')
    # Base constructor may create its conventional folder; constrain it to the
    # new root. Nothing is unpacked, trained, or written in the old run root.
    os.environ['nnUNet_results'] = str(output / '_native_constructor')
    os.environ['nnUNet_preprocessed'] = str(output / '_unused_preprocessed')
    os.environ['nnUNet_raw'] = str(output / '_unused_raw')
    os.environ['nnUNet_compile'] = 'false'
    import torch
    from .. import contract as c, data, training as t
    from .trainer import native_sources
    if status: status.bind(source_hashes=c.source_hashes(), native_source_hashes=native_sources())
    require(Path(c.__file__).resolve().is_relative_to(source), 'Wrong installed nnunetv2 package imported')
    if status:
        original_case_lookup = data._case_lookup
        def traced_case_lookup(current_manifest, cases):
            selected = list(cases) if cases is not None else []
            tokens = {case['case_token'] if isinstance(case, dict) else str(case) for case in selected}
            v_tokens = {case['case_token'] for case in current_manifest['cases'] if case['split'] == 'V'}
            stage = 'validation_input_admission' if tokens and tokens <= v_tokens else 'train_input_admission'
            status.update(stage=stage)
            return original_case_lookup(current_manifest, cases)
        data._case_lookup = traced_case_lookup
    old_root = Path(original['output_root']).resolve()
    # Validate the complete frozen training and validation roster before opening a run.
    if status: status.update(stage='manifest_admission')
    manifest = c.read_json(Path(original.get('manifest', old_root / 'manifest.json')))
    c.check_config_binding(original, manifest)
    c.validate_manifest(manifest, formal=True)
    c.method_config(original)
    bank_path = old_root / 'bank.json'
    require(bank_path.is_file(), 'Existing admitted bank.json required; no hidden bank creation')
    bank = c.read_json(bank_path)
    admission_reuse = None
    for rotation in bank.get('rotations', {}).values():
        for record in rotation.values():
            path = Path(record['path'])
            if not path.is_absolute():
                record['path'] = str((old_root / path).resolve())
    components = ('shared', 'projector')
    if status: status.update(stage='component_admission')
    bindings = {}
    for component in components:
        _, record = t._component_checkpoint(original, manifest, 0, component, False)
        bindings['0/' + component] = record
    _, mining_binding = t._mining_context(original, manifest, False)
    validation_tokens = sorted(case['case_token'] for case in manifest['cases'] if case['split'] == 'V')
    require(validation_tokens and not set(validation_tokens) & set(manifest['roles']['0']['student_fit']),
            'Held-out V must exist and be disjoint from U')
    cfg = copy.deepcopy(original)
    cfg['manifest'] = str(original.get('manifest', old_root / 'manifest.json'))
    cfg['output_root'] = str(output)
    # Mining and component artifacts stay exact; only Student output is new.
    cfg['mining_bank'] = str(Path(original.get('mining_bank') or old_root / 'mining_bank.json').resolve())
    cfg['teacher_root'] = str(old_root)
    check = dict(status='PREFLIGHT_PASS', arm=args.arm, seed=17, data_policy=manifest['data_policy'],
                 runner_kind='nnunet_native_epoch', objective_engine='v6_stage_step_hybrid',
                 manifest_sha256=c.json_hash(manifest), bank_bindings=bindings,
                 mining_binding=mining_binding, validation_cases=len(validation_tokens),
                 frozen_source_hashes=c.source_hashes(), admission_reuse=admission_reuse)
    if args.mode == 'check':
        print(json.dumps(check, indent=2))
        return 0
    from .trainer import (
        nnUNetTrainer_RescueCueDataset498NativeEpochV1 as Trainer, NativeEpochBoundaryStop, native_sources)
    if args.mode == 'export':
        require(args.export_output, 'Export output path required')
        receipt = c.read_json(output / 'student' / 'seed_17' / 'native_epoch_committed.json')
        validate_receipt(receipt, output / 'student' / 'seed_17')
        require(receipt['epoch_completed'] == 500 and receipt['successful_updates'] == 125000,
                'Formal export requires completed fixed-final budget')
        final = output / 'student' / 'seed_17' / 'checkpoint_final.pth'
        state = t.load_state(final)
        native = state.get('native_runner', {})
        require(native.get('native_source_hashes') == native_sources() and native.get('arm') == args.arm and
                native.get('checkpoint_role') == 'epoch_boundary_training_resume' and
                state.get('step') == 125000 and state.get('completed') is True,
                'Not this native version fixed-final checkpoint')
        committed = t.load_state(validate_receipt(receipt, output / 'student' / 'seed_17'))
        from ..inference import export_student, _weights_sha
        for key in ('manifest_sha256', 'bank_bindings', 'mining_binding'):
            require(state.get(key) == committed.get(key) == receipt.get(key) == check[key],
                    'Checkpoint, receipt or current training provenance differs: ' + key)
        require(state.get('data_policy') == committed.get('data_policy') == manifest['data_policy'],
                'Current data policy differs from final checkpoint')
        require(_weights_sha(state['network_weights']) == _weights_sha(committed['network_weights']),
                'Final weights differ from committed epoch500 generation')
        result = export_student(final, args.export_output)
        print(json.dumps(dict(status='FORMAL_FIXED_FINAL_EXPORTED', result=str(result)), indent=2))
        return 0
    require(torch.cuda.is_available(), 'Formal runner requires CUDA; no CPU method substitution')
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    require(free_bytes >= args.min_free_gib * 1024 ** 3, 'Insufficient free GPU memory: admission refused, no process restart')
    student_output = output / 'student' / 'seed_17'
    if args.resume_receipt:
        require(Path(args.resume_receipt).resolve() == student_output / 'native_epoch_committed.json', 'Wrong native resume path')
        require(not (student_output / 'STOP_AFTER_EPOCH').exists(), 'Remove stop sentinel explicitly before resume')
        saved_cfg = c.read_json(output / 'native_config.json')
        require(saved_cfg == cfg, 'Own-version resume configuration differs')
        require(c.read_json(output / 'bank.json') == bank, 'Own-version bank copy changed')
    else:
        # The only pre-existing content was created by this process's launch
        # heartbeat after main() enforced a fresh, empty arm directory.
        output.mkdir(parents=True, exist_ok=True)
        c.atomic_json(output / 'bank.json', bank)
        c.atomic_json(output / 'native_config.json', cfg)
    dataset_json = dict(channel_names={'0': 'T1', '1': 'T2'},
                        labels={'background': 0, 'tumor': 1, 'ignore': 2}, file_ending='.nii.gz')
    trainer = Trainer(c.load_archived_plans(), '3d_fullres', 0, dataset_json, unpack_dataset=False,
                      device=torch.device('cuda')).attach_native(cfg, args.arm, args.resume_receipt,
                          run_status=status, admission_reuse=admission_reuse)
    require(Trainer.run_training is __import__('nnunetv2.training.nnUNetTrainer.nnUNetTrainer',
            fromlist=['nnUNetTrainer']).nnUNetTrainer.run_training, 'Native base loop was overridden')
    try:
        trainer.run_training()
    except NativeEpochBoundaryStop as stopped:
        if status: status.close(status='stopped', reason='epoch_boundary_stop', stage='epoch_checkpoint_commit')
        print(json.dumps(dict(status='STOPPED_AT_COMMITTED_EPOCH_BOUNDARY', detail=str(stopped))))
        return 0
    finally:
        if trainer.native_engine is not None:
            trainer.native_engine.stream.close()
    print(json.dumps(dict(status='TRAINING_COMPLETE', arm=args.arm, successful_updates=trainer.native_engine.step)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
