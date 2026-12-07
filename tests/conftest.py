import os
import sys
from pathlib import Path

from hypothesis import settings

sys.path.insert(0, str(Path(__file__).parent))

settings.register_profile("default", max_examples=300, deadline=None)
# HYPOTHESIS_PROFILE=thorough pytest tests/test_safety_properties.py  -> the 10,000-stream claim
settings.register_profile("thorough", max_examples=10_000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
