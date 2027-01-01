"""Create a Python environment and run the RescueCue CPU tests."""
import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch", choices=("cpu", "cu118", "cu121", "cu124"), default="cpu",
                        help="Official PyTorch 2.5.1 wheel index (default: cpu)")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        parser.error("Run with Python 3.11, e.g. python3.11 bootstrap.py or py -3.11 bootstrap.py")
    root = Path(__file__).resolve().parent
    folder = root / ".venv"
    if folder.exists():
        parser.error(".venv already exists; use its Python or follow the manual install instructions.")
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
        env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    for key in ("nnUNet_raw", "nnUNet_results", "nnUNet_preprocessed"):
        env[key] = str(folder / "_unused" / key)
    venv.create(folder, with_pip=True)
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

    def run(*args):
        subprocess.run([str(python), "-m", *args], cwd=root, env=env, check=True)

    run("pip", "install", "--upgrade", "pip")
    run("pip", "install", "torch==2.5.1", "--index-url", f"https://download.pytorch.org/whl/{args.torch}")
    run("pip", "install", "-r", "requirements.txt")
    run("pip", "check")
    run("unittest", "discover", "-s", "tests", "-v")
    print(f"Ready. From the repository root: {python.relative_to(root)} -m workflows.demo")


if __name__ == "__main__":
    main()
