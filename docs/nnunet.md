# nnU-Net

RescueCue uses [nnU-Net v2.5.1](https://pypi.org/project/nnunetv2/2.5.1/) for the 3D network, data loading and sliding-window inference. [requirements.txt](../requirements.txt) pins the Python package and the [training guide](training.md) describes installation.

The [preprocessing modules](../rescuecue/RescueCue/preprocessing/) and [validation loader](../rescuecue/RescueCue/native/validation_loader.py) include adaptations of [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet). See the [Apache 2.0 license](../LICENSE.nnUNet) and the copyright notices in the source files.

Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. [nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z). *Nature Methods* 18, 203–211 (2021).
