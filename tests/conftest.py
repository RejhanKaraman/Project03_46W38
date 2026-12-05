"""Settings shared by all tests."""

from pathlib import Path
import sys

import matplotlib

# Plots are created but not shown during the tests
matplotlib.use("Agg")

# Make the windforecast package in the src folder importable
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))