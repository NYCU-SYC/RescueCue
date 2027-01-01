# RescueCue source guide

[Quick start](../README.md#quick-start) · [Training guide](../docs/training.md) · [Inference](../README.md#inference)

## From scans to predictions

| Stage | Implementation | Role |
| --- | --- | --- |
| 1. Data preparation | [local.py](RescueCue/local.py) · [data.py](RescueCue/data.py) · [preprocessing](RescueCue/preprocessing/) | Validate patient splits, normalize each full volume and resize each slice to 512 × 512 pixels. |
| 2. Teacher training | [networks.py](RescueCue/networks.py) · [teachers.py](../workflows/teachers.py) · [external_teachers.py](RescueCue/external_teachers.py) | Build, train and register the Full and Precontrast (`shared`) Teachers. |
| 3. Region mining | [mining.py](RescueCue/mining.py) · [matching.py](RescueCue/matching.py) | Match connected components to reference lesions and identify priority regions. |
| 4. Residual projection | [cues.py](RescueCue/cues.py) · [core.py](RescueCue/core.py) | Compute local T1W/T2W cues and learn a correction to the Precontrast Teacher probability. |
| 5. Student training | [training.py](RescueCue/training.py) · [trainer.py](RescueCue/native/trainer.py) · [commit.py](RescueCue/native/commit.py) | Apply supervised and distillation losses, monitor validation and save epoch checkpoints. |
| 6. Deployment | [inference.py](RescueCue/inference.py) | Export the Student and restore predictions to the native T1W grid. |

## Configuration

- [contract.py](RescueCue/contract.py) defines channel order, training settings and validation rules.
- [plans.json](RescueCue/assets/plans.json) defines the network architecture. [dataset498_data_plans.json](RescueCue/assets/dataset498_data_plans.json) specifies full-field preprocessing.
- [workflows/train.py](../workflows/train.py) runs the stages in order. [workflows/demo.py](../workflows/demo.py) exercises the pipeline on synthetic data.
- [requirements.txt](../requirements.txt) installs the [nnU-Net v2.5.1](../docs/nnunet.md) as `nnunetv2`. Import RescueCue modules through `rescuecue`, for example `from rescuecue.networks import build_network`.
