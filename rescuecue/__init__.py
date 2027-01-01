"""Expose the RescueCue implementation as rescuecue.*."""
from pathlib import Path

__path__[:] = [str(Path(__file__).resolve().parent / "RescueCue")]
