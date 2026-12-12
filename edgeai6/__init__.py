"""Reproducible TinyML UCI-HAR benchmark (6-channel, four architectures).

The package is intentionally import-light: TensorFlow is imported lazily by the
modules that need it so that ``edgeai6.data`` can be used (and tested) without
initialising a GPU.
"""

import os

# Keep TensorFlow's internal INFO/WARNING chatter out of the benchmark console;
# errors are still printed, and the benchmark emits its own GPU report.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

__version__ = "1.0.0"
