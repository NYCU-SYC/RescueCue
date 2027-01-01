# Training RescueCue

[Data layout](../README.md#prepare-the-data) · [Settings](#training-settings) · [Run by stage](#run-by-stage) · [Recovery](#recovery) · [Inference](../README.md#inference)

## Environment

Follow the [quick start](../README.md#quick-start) to install RescueCue. For manual installation, activate a clean Python 3.11 environment and run these commands from the repository root.

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Choose the [PyTorch build](https://pytorch.org/get-started/previous-versions/#v251) that matches your environment. The installer supports `cu124`, `cu121`, `cu118` and `cpu`. The Student training launcher checks for at least 20 GiB of free GPU memory. Allow disk space for 500 epoch checkpoints, including optimizer states.

## Configuration

Copy [configs/local.example.json](../configs/local.example.json) to `config.json`, set `"template": false` and supply paths to the data, split CSV, prepared data and teacher checkpoints. The [launcher](../workflows/train.py) resolves paths relative to the configuration file. Use `--config PATH` to select a different file.

### Patient-level splits

Use one pseudonymous `patient_id` for all examinations from the same person. The [CSV reader](../rescuecue/RescueCue/local.py) rejects duplicate case IDs and patients spanning training and validation. Include reference lesions in the validation set for foreground Dice monitoring.

## Training settings

Supply T1W, T2W, T1c and the reference mask already registered to the native T1W grid. The [preprocessor](../rescuecue/RescueCue/preprocessing/default_preprocessor.py) applies per-channel z-score normalization over the entire volume, including zero-valued margins. It keeps the full field of view and resizes each slice to 512 × 512 pixels. Slice count and slice spacing are unchanged. In-plane spacing follows the original field of view along each axis. At inference, the foreground probability map is resized directly to the native T1W grid. Lesion identifiers are assigned on the native grid and transported as categorical maps.

| Stage | Input | Default updates | Optimizer |
| --- | --- | ---: | --- |
| Full Teacher (`full`) | T1W, T1c, T2W | 125,000 | SGD |
| Precontrast Teacher (`shared`) | T1W, T2W | 125,000 | SGD |
| Residual projector | 64 Precontrast Teacher features, one probability and eight local cues per voxel | 12,000 | AdamW |
| Student | T1W, T2W | 500 epochs × 250 updates | SGD |

### Supervised Teacher training

[Teachers](../workflows/teachers.py) and the [student](../rescuecue/RescueCue/training.py) use the same four-stage PlainConvUNet and masked cross-entropy plus foreground Dice. Each update draws one examination uniformly with replacement and samples a 16 × 512 × 512 patch. Foreground centering is requested with probability 0.7.

The precontrast teacher and student use seed 17 for examination sampling. The student initializes directly from 17. The precontrast teacher draws its initialization seed from a dedicated CPU generator seeded with 17. The training record stores both seeds and a digest of the initial weights.

Training uses SGD with Nesterov momentum 0.99, weight decay 0.00003 and a gradient norm limit of 12. The learning rates follow these zero-based schedules.

| Network | Learning rate | Timing |
| --- | --- | --- |
| Full and precontrast teachers | `0.0005 × (1 − i / 125000)^0.9` | Before every update `i` from 0 to 124,999 |
| Student | `0.0005 × (1 − e / 500)^0.9` | At the start of epoch `e` from 0 to 499, fixed for 250 updates |

A retried batch keeps its learning rate. The final checkpoint is used after 125,000 updates.

### Region mining and distillation

1. [Mine priority regions](../rescuecue/RescueCue/mining.py) on training examinations. Threshold each Teacher's native probability map at 0.5 and match 26-connected components to lesions one-to-one at IoU ≥ 0.20. Prioritize lesions detected only by the Full Teacher. Unmatched prediction voxels more than 2 mm from reference lesions define hard background.
2. [Fit the projector](../rescuecue/RescueCue/core.py) to the signed Full minus Precontrast probability residual. Retain the residual where the Full Teacher reduces binary cross-entropy by at least 0.01. The projector draws 8,192 voxels per patch and trains for 12,000 updates with AdamW at a constant learning rate of 0.001. Its 64-channel feature normalization divides by `sqrt(mean(h²) + 1e-6)`. It uses [local cues](../rescuecue/RescueCue/cues.py) computed over 9, 21 and 35 pixel windows.
3. [Train the Student](../rescuecue/RescueCue/training.py) with the segmentation objective alone for 50 epochs. Increase the distillation weight to 0.25 over the next 50 epochs. Apply the distillation loss only where the projected target moves the Student probability toward the reference label.

## Run by stage

For a fresh run, use `python -m workflows.train`. To run the same workflow in stages, execute the commands below in order. Stage ranges include both endpoints.

```bash
python -m workflows.train --dry-run
python -m workflows.train --stop-after prepare
python -m workflows.train --start-at full --stop-after register-shared
python -m workflows.train --start-at mine --stop-after check
python -m workflows.train --start-at student
```

The last command trains the Student and exports the final checkpoint to `../runs/student.pth` with the example configuration. Use fresh destinations for each run.

### Use existing Teachers

Set `teacher_sources.full` and `teacher_sources.shared` to the completed teacher checkpoints and retain their generated JSON sidecars alongside them. Registration checks channel order, the checkpoint digest, patient-split training roster, preprocessing geometry and completed update count. Run `python -m workflows.train --external-teachers` on a fresh preparation directory, or add `--start-at register-full` if preparation is complete.

## Recovery

Resume with the original source revision, environment, paths, training split and artifacts. The launcher checks the saved state before continuing.

| Last interrupted stage | Command |
| --- | --- |
| Full Teacher | `python -m workflows.train --start-at full --resume` |
| Precontrast Teacher | `python -m workflows.train --start-at shared --resume` |
| Region mining | `python -m workflows.train --start-at mine` |
| Projector | `python -m workflows.train --start-at projector` |
| Student | `python -m workflows.train --start-at student --resume` |
| Export after completed training | `python -m workflows.train --start-at export` |

Student recovery uses the last committed epoch receipt. Remove any `STOP_AFTER_EPOCH` file used to pause the run before resuming.

### Student compatibility

Use the [inference command](../README.md#inference) for a supported Student export. To re-export a completed Student checkpoint to a new file, call the Python API.

```python
from rescuecue.inference import export_student

export_student("../runs/student/student/seed_17/checkpoint_final.pth", "../runs/student-reexport.pth")
```

The loader validates the source manifest, architecture and inference settings. It selects the preprocessing geometry recorded with the weights. Re-export preserves the original training metadata. Diagnostic exports require explicit diagnostic mode.
