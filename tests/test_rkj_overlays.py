import numpy as np
import pytest
from pickymate import structural as s

def test_mask_orientation():
    a=np.arange(24).reshape(2,3,4)
    np.testing.assert_array_equal(s.mask_slice(a,"x",2),a[:,:,2].T)
    np.testing.assert_array_equal(s.mask_slice(a,"y",1),a[:,1,:])

def test_fourier_weights():
    a=np.random.default_rng(42).normal(size=(7,7,7))
    b=2*a
    avg,weights=s.fourier_average([a,b],[np.ones_like(a),np.zeros_like(a)])
    np.testing.assert_allclose(avg,a,atol=1e-6)
    assert np.all(weights==1)
    w=np.ones_like(a);w[1,2,3]=0
    with pytest.raises(ValueError,match="Hermitian"):
        s.fourier_average([a],[w])
