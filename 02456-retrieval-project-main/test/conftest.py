import os

# numpy (MKL) and torch load two OpenMP runtimes on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")  # test_encoder.py calls plt.show(): no windows during pytest
