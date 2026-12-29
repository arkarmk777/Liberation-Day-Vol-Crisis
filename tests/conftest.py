from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def strikes() -> np.ndarray:
    return np.arange(4600.0, 6601.0, 25.0)
