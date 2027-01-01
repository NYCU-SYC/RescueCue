"""Run the local-data workflow in separate processes, from NIfTI to a Student export."""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from rescuecue import contract as c

STAGES = ("prepare", "full", "shared", "register-full", "register-shared",
          "mine", "projector", "check", "student", "export")


def plan(args, config):
    c.require(config["schema"] == c.LOCAL_CONFIG, "Use the local template at configs/local.example.json")
    root = Path(config["output_root"]).resolve()
    student = root.parent / "student"
    export = root.parent / "student.pth"
    lo, hi = STAGES.index(args.start_at), STAGES.index(args.stop_after)
    c.require(lo <= hi, "Invalid stage range")
    stages = list(STAGES[lo:hi + 1])
    if args.external_teachers:
        stages = [s for s in stages if s not in ("full", "shared")]
    c.require(stages and (not args.resume or stages[0] in ("full", "shared", "student")),
              "Use --resume with --start-at full, shared or student")
    if "student" in stages or "export" in stages:
        repository = Path(__file__).resolve().parents[1]
        for folder in (root, Path(config["raw_root"]).resolve(), repository):
            c.require(not student.is_relative_to(folder) and not folder.is_relative_to(student),
                      f"Student output {student} overlaps code, prepared data or raw inputs")
        if "student" in stages and not (args.resume and stages[0] == "student"):
            c.require(not student.exists() or not any(student.iterdir()), "Use a fresh Student output directory")
        if "export" in stages:
            c.require(not export.exists(), f"Refusing to overwrite {export}")
    if any(s in stages for s in ("full", "shared")):
        from .teachers import destinations
        for view, path in destinations(config).items():
            if view in stages:
                c.require(not path.exists() and not Path(str(path) + ".json").exists(),
                          f"Teacher output exists: {path}. Use --external-teachers for an existing pair.")
                c.require(not path.is_relative_to(student) and path != export,
                          "Teacher and Student destinations must not overlap")
    common = ["--config", str(Path(args.config).resolve())]
    commands = {}
    for stage in stages:
        if stage in ("full", "shared"):
            cmd = ["workflows.teachers", *common, "--view", stage, "--steps", str(c.TOTAL_STEPS)]
            if args.resume and stage == stages[0]:
                cmd.append("--resume")
        elif stage in ("check", "student", "export"):
            mode = "formal" if stage == "student" else stage
            cmd = ["rescuecue.native.run", *common, "--output-root", str(student), "--mode", mode]
            if stage == "export":
                cmd.extend(["--export-output", str(export)])
            if stage == "student" and args.resume and stage == stages[0]:
                cmd.extend(["--resume-receipt", str(student / "student/seed_17/native_epoch_committed.json")])
        elif stage.startswith("register-"):
            cmd = ["rescuecue.prepare", *common, "register", "--view", stage.split("-")[1]]
        else:
            cmd = ["rescuecue.prepare", *common, stage]
        commands[stage] = [sys.executable, "-m", *cmd]
    return commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--start-at", choices=STAGES, default="prepare")
    parser.add_argument("--stop-after", choices=STAGES, default="export")
    parser.add_argument("--external-teachers", action="store_true", help="Register existing weights instead of fitting")
    parser.add_argument("--resume", action="store_true", help="Resume the first stage (full, shared or student)")
    parser.add_argument("--dry-run", action="store_true", help="Check configuration and show commands without running")
    args = parser.parse_args(argv)
    config = c.load_config(args.config)
    commands = plan(args, config)
    root = Path(config["output_root"]).resolve()
    if args.dry_run:
        quote = subprocess.list2cmdline if os.name == "nt" else shlex.join
        for stage, command in commands.items():
            print(f"# {stage}\n{quote(['python', *command[1:]])}")
        return
    if set(commands) & {"full", "shared", "mine", "projector", "student"}:
        import torch
        c.require(torch.cuda.is_available(), "CUDA required. For a CPU-only walkthrough run python -m workflows.demo")
        if "student" in commands:
            c.require(torch.cuda.mem_get_info(0)[0] >= 20 * 1024**3, "Student admission needs 20 GiB free GPU memory")
    env = os.environ.copy()
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        env[key] = str(root / "_unused" / key)
    for stage, command in commands.items():
        print(f"\n=== {stage} ===", flush=True)
        subprocess.run(command, check=True, env=env)
        if stage == "projector":
            summary = c.read_json(root / "bank/rotation_0/projector_run_summary.json")
            c.require(summary["completed"], "Projector stopped early. Restart with --start-at projector.")
        if stage == "student":
            completed = root.parent / "student/student/seed_17/native_training_completed.json"
            c.require(completed.is_file(), "Student stopped before completion; export was not attempted.")


if __name__ == "__main__":
    main()
