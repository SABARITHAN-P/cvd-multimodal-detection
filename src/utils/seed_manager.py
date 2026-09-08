"""
Deterministic Random Seed Manager
=================================
Ensures complete experimental reproducibility across Python, NumPy, and Scikit-Learn.
"""

import os
import random
import numpy as np


def seed_everything(seed: int = 42):
    """Sets random seeds across all active random number generators."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

