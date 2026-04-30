import os
import sys

# Ensure the project root is importable when running under Vercel.
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app as app  # noqa: E402

