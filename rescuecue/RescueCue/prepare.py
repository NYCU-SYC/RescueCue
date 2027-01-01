"""Prepare the RescueCue fitting set, register frozen teachers, mine masks, and fit the projector."""
from __future__ import annotations

import argparse
import json

from .contract import load_config, require


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Local training configuration")
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("prepare", help="Verify paired inputs and build the training manifest")
    teacher = commands.add_parser("register", help="Validate and freeze one external Teacher")
    teacher.add_argument("--view", required=True, choices=["shared", "full"])
    mining = commands.add_parser("mine", help="Mine rescue and hard-background components on train only")
    mining.add_argument("--device", default="cuda")
    projector = commands.add_parser("projector", help="Fit the RescueCue residual projector")
    projector.add_argument("--device", default="cuda")
    projector.add_argument("--resume", help="Resume a matching projector checkpoint")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    require(not config.get("diagnostic"), "The training CLI does not accept diagnostic configurations")
    if args.stage == "prepare":
        from .data import prepare

        manifest = prepare(config)
        result = {"cases": len(manifest["cases"]), "training": len(manifest["roles"]["0"]["student_fit"])}
    elif args.stage == "register":
        from .external_teachers import import_teacher
        from .training import _manifest, register_component

        manifest = _manifest(config)
        result = import_teacher(config["teacher_sources"][args.view], args.view, config, manifest)
        register_component(config, manifest, 0, args.view, result["path"], False)
    elif args.stage == "mine":
        from .mining import mine

        bank = mine(config, device=args.device)
        result = {"cases": len(bank["cases"]), "complete": bank["complete"]}
    else:
        from .training import StageRunner

        runner = StageRunner(config, stage="projector", device=args.device)
        result = runner.run(resume=args.resume)
    print(json.dumps(result, indent=2, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
