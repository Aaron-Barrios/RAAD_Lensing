"""Exercise transformed response channels and support-dependent blending."""
import unittest

import numpy as np

from regression.eht_unified import blend, cubic, decode, kernel_fit, responses


class UnifiedTests(unittest.TestCase):
    def test_response_round_trip(self):
        y = np.column_stack([np.linspace(.01, .999, 23), np.linspace(.1, 89.9, 23)])
        channels = responses(y)
        for ch in range(5):
            np.testing.assert_allclose(decode(channels[:, ch],ch), y[:,int(ch>=3)], atol=1e-10)

    def test_multiple_responses_and_affine_limit(self):
        x = np.random.default_rng(46).normal(size=(27,4))
        labels = np.column_stack([x, 2*x[:,0]+x[:,1]])
        model = kernel_fit(x, labels, 4, .001)
        full, affine, distance = cubic(x,model)
        np.testing.assert_allclose(full,labels,atol=1e-8)
        np.testing.assert_allclose(affine,labels,atol=1e-8)
        np.testing.assert_allclose(distance,0,atol=1e-12)
        np.testing.assert_allclose(blend(2.,5.,np.array([0.,100.]),.1),[2.,5.])
