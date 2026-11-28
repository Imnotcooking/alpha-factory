"""Public Streamlit entry point for the synthetic Alpha Factory showcase."""

from pathlib import Path
import sys

# The Streamlit console command adds the entry point's directory to sys.path.
# Package imports also need its parent on managed hosts.
repository_root = str(Path(__file__).resolve().parent.parent)
if repository_root not in sys.path:
    sys.path.insert(0, repository_root)

from showcase.native_research.navigation import main


main(public_operations_url="https://imnotcooking.github.io/alpha-factory")
