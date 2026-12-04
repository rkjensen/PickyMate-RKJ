import numpy as np
import pytest
from pickymate.coordinates import normalize

def test_one_based_edges():
    np.testing.assert_array_equal(normalize([[1,1,1],[960,928,500]], (960,928,500), 1), [[0,0,0],[959,927,499]])

def test_zero_based_edges():
    np.testing.assert_array_equal(normalize([[0,0,0],[9,9,9]], (10,10,10)), [[0,0,0],[9,9,9]])

@pytest.mark.parametrize("coords", [[[10,1,1]], [[-1,1,1]], [[float("nan"),1,1]]])
def test_invalid(coords):
    with pytest.raises(ValueError):
        normalize(coords, (10,10,10))

def test_real_tutorial_coordinates():
    from pathlib import Path
    from pickymate.metadata import load_particle_list
    root = Path(__file__).resolve().parents[1]
    xyz = load_particle_list(root/"tutorial/GapStop_ribosomes/TS_028.txt")
    assert len(xyz)==16737
    with pytest.raises(ValueError, match="43 particle"):
        normalize(xyz, (960,928,500), 0)
    assert len(normalize(xyz, (960,928,500), 1))==16737
