# SPDX-License-Identifier: MPL-2.0
"""Make offline developer tools importable during unittest discovery."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lift/tools"))
