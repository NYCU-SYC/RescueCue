"""Pretrain one supervised Teacher on a prepared local split, before RescueCue training."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from rescuecue import contract as c, training as t
from rescuecue.core import segmentation_loss
from rescuecue.data import IndexedBatchStream
from rescuecue.networks import build_network, model_plans_for_view, select_view


def destinations(config):
    """The same paths are outputs here and read-only inputs to RescueCue registration."""
    c.require(config.get("schema") == c.LOCAL_CONFIG, "Teacher fitting is local-data only")
    targets = {v: Path(config["teacher_sources"][v]).resolve() for v in ("full", "shared")}
    files = list(targets.values()) + [Path(str(p) + ".json") for p in targets.values()]
    c.require(len(set(files)) == 4, "Use distinct Teacher checkpoint and sidecar paths")
    for path in files:
        c.require(not path.is_relative_to(Path(config["raw_root"]).resolve())
                  and path != Path(config["splits_csv"]).resolve()
                  and not path.is_relative_to(Path(config["output_root"]).resolve()),
                  "Keep Teacher files separate from raw inputs, splits and prepared data")
    return targets


def _update(network, optimizer, scaler, batch, view, device):
    # The shared loader has already excluded T1c before augmentation.
    data = select_view(batch["data"], "full") if view == "full" else batch["data"]
    c.require(data.shape[:2] == (1, len(c.CHANNELS[view])), "Wrong Teacher input shape")
    x = data.to(device)
    y, valid = batch["y"].to(device), batch["valid"].to(device)
    for _ in range(17):
        optimizer.zero_grad(set_to_none=True)
        with t.autocast(device):
            logits = network(x)
        loss = segmentation_loss(logits, y, valid)
        c.require(bool(torch.isfinite(loss)), "Non-finite supervised loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), c.RECIPE["student_grad_clip"])
        if not bool(torch.isfinite(norm)):
            c.require(scaler.is_enabled(), "Non-finite Teacher gradients")
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            continue  # retry this exact batch, not a new draw
        scaler.step(optimizer)
        scaler.update()
        return float(loss.detach())
    raise c.CRPDContractError("Repeated Teacher gradient overflow; no update committed")


def fit(config, view, steps=c.TOTAL_STEPS, device="cuda", *, resume=False, diagnostic=False):
    """Fit the requested view; only completed runs produce registerable files."""
    targets = destinations(config)
    c.require(view in targets and type(steps) is int and steps > 0, "Invalid Teacher view or steps")
    c.require(int(os.environ.get("WORLD_SIZE", "1")) == 1, "Use one process per Teacher")
    output = targets[view]
    sidecar = Path(str(output) + ".json")
    c.require(not output.exists() and not sidecar.exists(), f"Refusing to overwrite {output} or its sidecar")
    latest = Path(config["output_root"]) / "teacher_training" / f"{view}_latest.pth"
    c.require(resume == latest.is_file(), "Use --resume only with an existing matching Teacher checkpoint")
    manifest = t._manifest(config)
    c.require(bool(manifest.get("diagnostic")) == diagnostic, "Diagnostic Teacher scope mismatch")
    c.validate_manifest(manifest, formal=not diagnostic)
    cases = manifest["roles"]["0"]["student_fit"]
    device = torch.device(device)
    c.require(device.type == "cpu" or (device.type == "cuda" and torch.cuda.is_available()),
              "CUDA unavailable; install a compatible PyTorch build")
    seed = 17 if view == "shared" else c.ROLE_SEED
    initial_seed = c.initialization_seed(view)
    c.require(diagnostic or steps == c.TOTAL_STEPS, "Formal Teachers require 125000 updates")
    recipe = {key: c.RECIPE[key] for key in ("initial_lr", "momentum", "weight_decay", "nesterov")}
    binding = dict(schema="rescuecue-supervised-teacher-v1", view=view, channels=c.CHANNELS[view],
                   seed=seed, sampling_seed=seed, initialization_seed=initial_seed,
                   scheduler=c.TEACHER_SCHEDULER, steps_per_epoch=c.STEPS_PER_EPOCH,
                   geometry_contract=c.geometry_contract(), steps=steps, device=str(device), diagnostic=diagnostic,
                   optimizer=recipe, poly_power=c.RECIPE["poly_power"],
                   manifest_sha256=c.json_hash(manifest), sources=c.source_hashes(),
                   trainer_sha256=c.file_sha(__file__), runtime=c.runtime_fingerprint())
    t.seed_everything(initial_seed)
    network = build_network(model_plans_for_view(view), device=device, view=view, deep_supervision=True)
    from rescuecue.inference import _weights_sha
    binding["initialization_sha256"] = _weights_sha(network.state_dict())
    network.train()
    optimizer = torch.optim.SGD(network.parameters(), lr=recipe["initial_lr"], momentum=recipe["momentum"],
                                nesterov=recipe["nesterov"], weight_decay=recipe["weight_decay"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    runtime = config.get("runtime", {})
    with IndexedBatchStream(manifest, cases, seed, workers=int(runtime.get("workers", 0)),
                            prefetch=int(runtime.get("prefetch", 2)), include_privileged=view == "full") as stream:
        if resume:
            state = t.load_state(latest)
            c.require(state["binding"] == binding, "Teacher resume data, code, view, runtime or budget changed")
            stream.load_state_dict(state["stream"])
            c.require(0 < stream.step == state["step"] <= steps, "Teacher resume cursor mismatch")
            t._validate_weights(network, state["weights"])
            network.load_state_dict(state["weights"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            t.restore_rng(state["rng"])
            del state
        for i in range(stream.step, steps):
            batch = next(stream)
            c.require(batch["case_token"] in cases, "Teacher sample outside train split")
            # Retry overflows within _update at the same rate and resume at stream.step.
            optimizer.param_groups[0]["lr"] = learning_rate(i, steps)
            loss = _update(network, optimizer, scaler, batch, view, device)
            if (i + 1) % 25 == 0 or i == 0 or i + 1 == steps:
                print(f"{view} Teacher: {i + 1}/{steps}  loss={loss:.5f}", flush=True)
            if (i + 1) % c.STEPS_PER_EPOCH == 0 or i + 1 == steps:
                c.atomic_torch_save(latest, dict(binding=binding, step=i + 1, stream=stream.state_dict(),
                                                 weights=network.state_dict(), optimizer=optimizer.state_dict(),
                                                 scaler=scaler.state_dict(), rng=t.capture_rng()))
    c.require(c.source_hashes() == binding["sources"] and c.file_sha(__file__) == binding["trainer_sha256"],
              "Teacher source changed during training")
    c.validate_manifest(manifest, formal=not diagnostic)
    weights = network.cpu().state_dict()
    t._validate_weights(network, weights)
    c.require(not output.exists() and not sidecar.exists(), "Teacher output appeared during training")
    c.atomic_torch_save(output, weights)
    c.atomic_json(sidecar, dict(view=view, channels=c.CHANNELS[view], sha256=c.file_sha(output),
                                source=f"RescueCue local supervised {view}, {steps} updates, seed {seed}",
                                training_case_ids=cases, training=binding))
    return output


def learning_rate(update, steps=c.TOTAL_STEPS):
    """Polynomial decay before each successful Teacher update, indexed from zero."""
    c.require(0 <= update < steps, "Teacher update outside the training budget")
    return c.RECIPE["initial_lr"] * (1 - update / steps) ** c.RECIPE["poly_power"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--view", required=True, choices=("full", "shared"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=c.TOTAL_STEPS, choices=[c.TOTAL_STEPS])
    parser.add_argument("--resume", action="store_true", help="Continue this view's latest saved update")
    args = parser.parse_args(argv)
    print(fit(c.load_config(args.config), args.view, args.steps, args.device, resume=args.resume))


if __name__ == "__main__":
    main()
