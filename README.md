# RescueCue

**Brain tumor detection on precontrast MRI for stereotactic radiosurgery**

RescueCue learns from contrast-enhanced MRI during training. At inference, a single 3D network takes co-registered T1W and T2W images and returns a lesion probability map and binary mask in the original T1W space.

[Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Source guide](rescuecue/README.md)

## Method

1. **Train two teachers.** The full teacher uses T1W, T1c and T2W. The precontrast teacher uses T1W and T2W.
2. **Identify rescue lesions and hard background.** Compare frozen teacher predictions with the training annotations to find lesions detected only by the full teacher and unmatched regions away from lesions.
3. **Learn a correction.** A projector uses precontrast features and eight local MRI descriptors to predict the part of the teacher difference that favors the annotation.
4. **Train the student.** Combine segmentation and distillation losses. The corrected target contributes only where it moves the student prediction toward the reference label.

## Quick start

Use **Python 3.11**. The installer sets up [nnU-Net v2.5.1](docs/nnunet.md) and the other pinned dependencies.

```bash
git clone https://github.com/NYCU-SYC/RescueCue.git
cd RescueCue
```

From the repository root, choose one installation command and activate the resulting environment. Both options run the CPU tests.

| Environment | Linux | Windows PowerShell |
| --- | --- | --- |
| CPU demo | `python3.11 bootstrap.py` | `py -3.11 bootstrap.py` |
| NVIDIA GPU | `python3.11 bootstrap.py --torch cu124` | `py -3.11 bootstrap.py --torch cu124` |
| Activate | `source .venv/bin/activate` | `.\.venv\Scripts\Activate.ps1` |

Run a short example with synthetic NIfTI images. It exercises both Teachers, region mining, the projector, the Student and diagnostic inference.

```bash
python -m workflows.demo
```

## Training

### Prepare the data

Place `private/` alongside the repository. Provide four co-registered NIfTI files per examination, using the same case ID in all filenames.

| File for examination `A01` | Contents |
| --- | --- |
| `private/dataset/imagesTr/A01_0000.nii.gz` | Precontrast T1W |
| `private/dataset/imagesTr/A01_0001.nii.gz` | T2W |
| `private/dataset/imagesTr/A01_0002.nii.gz` | Contrast-enhanced T1W |
| `private/dataset/labelsTr/A01.nii.gz` | Binary reference mask, 0 for background and 1 for lesion |

List each examination once in `private/splits.csv`. Assign every visit from a patient to the same split using a stable pseudonymous patient ID. The example includes two examinations from patient `P01`.

```csv
case_id,patient_id,split
A01,P01,train
A02,P01,train
B01,P02,val
```

Only `train` examinations enter model fitting and region mining. The student uses `val` for monitoring. Each channel is z-score normalized over the full field of view. Each slice is resized to 512 × 512 pixels, preserving the original slice count and through-plane spacing.

### Train and export

Copy [configs/local.example.json](configs/local.example.json) to `config.json` in the repository root. Set `"template": false` and check the paths relative to that file. Use fresh output directories. Training uses one CUDA GPU.

```bash
python -m workflows.train --dry-run
python -m workflows.train
```

The first command previews the stages. The second runs the [training workflow](workflows/train.py) and exports the final Student to `../runs/student.pth` with the example configuration. The precontrast teacher and student sample examinations in the same order with seed **17** and start from independent weights. Both teachers use polynomial learning-rate decay per update. The student uses polynomial decay per epoch.

See the [training guide](docs/training.md) for model settings, staged execution, existing Teacher weights and checkpoint recovery.

## Inference

Supply the exported Student and a co-registered T1W/T2W pair. The student resizes the full probability map directly to the original T1W grid. Use `--device cpu` for CPU inference.

```bash
python -m rescuecue.inference --export ../runs/student.pth --t1 ../input/T1w.nii.gz --t2 ../input/T2w.nii.gz --output-prefix ../output/prediction --device cuda
```

| Output | Contents |
| --- | --- |
| `prediction_probability.nii.gz` | Lesion probability on the native T1W grid |
| `prediction_mask.nii.gz` | Binary mask at probability ≥ 0.5 |
| `prediction_report.json` | Image geometry, inference settings and file checksums |

## Data and attribution

For research use. Supply your own co-registered images and annotations. Keep scans, identifiers, weights and outputs outside the repository.

RescueCue builds on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) by Isensee et al. See the [upstream citation and source details](docs/nnunet.md) and [Apache License 2.0](LICENSE.nnUNet) for nnU-Net and the adapted preprocessing, resampling and validation loader files.
