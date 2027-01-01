"""A disposable synthetic RescueCue walkthrough. Never produces a formal model."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from rescuecue import contract as c


def make_inputs(root):
    """Create a small paired training case and a negative validation case."""
    for name in ("imagesTr", "labelsTr"):
        (root / "raw" / name).mkdir(parents=True)
    split = root / "splits.csv"
    split.write_text("case_id,patient_id,split\nsampleA,pA,train\nsampleB,pB,val\n", encoding="utf-8")
    rng = np.random.default_rng(17)
    for token in ("sampleA", "sampleB"):
        mask = np.zeros((2, 40, 48), dtype=np.uint8)
        if token == "sampleA":
            mask[0, 16:24, 18:26] = 1
        for i in range(4):
            x = mask if i == 3 else rng.normal(size=mask.shape).astype(np.float32)
            image = sitk.GetImageFromArray(x)
            image.SetSpacing((0.7, 0.7, 3.0))
            name = f"labelsTr/{token}.nii.gz" if i == 3 else f"imagesTr/{token}_{i:04d}.nii.gz"
            sitk.WriteImage(image, str(root / "raw" / name))
    cfg = {"schema": c.LOCAL_CONFIG, "raw_root": "raw", "splits_csv": "splits.csv",
           "output_root": "prepared", "teacher_sources": {"full": "full.pth", "shared": "shared.pth"}}
    path = root / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return c.load_config(path)


def run(root, device):
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(root / key)
    from rescuecue import data, external_teachers, inference, mining, training
    from .teachers import fit

    c.require(device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    threads = min(torch.get_num_threads(), 6)
    torch.set_num_threads(threads)
    config = make_inputs(root)
    config["diagnostic"] = True
    if device == "cpu":
        config["diagnostic_patch_size"] = [2, 256, 256]
    print(f"Preparing two synthetic NIfTI cases ({device}, diagnostic only)", flush=True)
    manifest = data.prepare(config)
    for view in ("full", "shared"):
        path = fit(config, view, steps=1, device=device, diagnostic=True)
        receipt = external_teachers.import_teacher(path, view, config, manifest)
        training.register_component(config, manifest, 0, view, receipt["path"], True)
    print("Mining with both frozen Teachers (TTA8)...", flush=True)
    torch.set_num_threads(threads)
    bank = mining.mine(config, device=device, diagnostic=True)
    c.require(bank["complete"] and len(bank["cases"]) == 1, "Expected one training case")
    for stage in ("projector", "student"):
        runner = training.StageRunner(config, stage=stage, device=device, diagnostic=True)
        result = runner.run(max_steps=1)
        c.require(result["applied_steps"] == 1 and not result["completed"], "Expected one diagnostic update")
        del runner
    export = root / "diagnostic.pth"
    inference.export_student(result["checkpoint"], export, diagnostic=True)
    torch.set_num_threads(threads)
    if device == "cuda":
        # Use the real deployment tile and the raw held-out pair, never its T1c or mask.
        images = root / "raw/imagesTr"
        report = inference.predict(export, images / "sampleB_0000.nii.gz", images / "sampleB_0001.nii.gz",
                                   root / "prediction", device, allow_diagnostic=True)
        probability = sitk.GetArrayFromImage(sitk.ReadImage(report["outputs"]["probability"]))
        mask = sitk.GetArrayFromImage(sitk.ReadImage(report["outputs"]["mask"]))
        c.require(probability.shape == (2, 40, 48) and np.isfinite(probability).all()
                  and np.array_equal(mask, probability >= 0.5), "Invalid native-space prediction")
        print("Verified native-grid NIfTI probability and mask.")
    else:
        model, _, _, _ = inference.load_student(export, device, allow_diagnostic=True)
        batch = next(iter(data.diagnostic_batches(manifest, ["sampleB"], include_privileged=False)))
        torch.set_num_threads(threads)
        tile = batch["data"][0]
        scores = inference.predict_array(model, tile, config["diagnostic_patch_size"], device)
        c.require(scores.shape == tile.shape and bool(scores.isfinite().all()), "Invalid Student tile")
        print("Verified a two-channel validation tile.")
    print("PASS: both Teachers, mining, projector, Student warm-up, diagnostic export and TTA8.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="rescuecue-") as folder:
        run(Path(folder), args.device)


if __name__ == "__main__":
    main()
