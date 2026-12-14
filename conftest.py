# conftest.py — pytest root configuration
# Ensures walk_forward_validator.py is importable from the tests/ subdirectory

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
