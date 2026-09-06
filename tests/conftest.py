"""
Pytest Fixtures Configuration
=============================
Shared fixtures for synthetic testing.
"""

import numpy as np
import pytest


@pytest.fixture
def synthetic_fundus_image():
    """Generates a synthetic 512x512 RGB fundus image."""
    return (np.random.rand(512, 512, 3) * 255).astype(np.uint8)


@pytest.fixture
def synthetic_echo_cine():
    """Generates a synthetic 30-frame 256x256 grayscale echocardiogram sequence."""
    return (np.random.rand(30, 256, 256) * 255).astype(np.uint8)

