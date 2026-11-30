"""Standalone preview of the public Research workspace."""

from pathlib import Path
import sys

repository = str(Path(__file__).resolve().parent.parent)
if repository not in sys.path:
    sys.path.insert(0, repository)

from showcase.native_research.navigation import main

main()
