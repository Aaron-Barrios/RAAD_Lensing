"""Regression checks for continuous neural inversion and direct weight selection."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .eht_hybrid_neural import neural_pair, stack_weights


class HybridChecks(unittest.TestCase):
    def test_weights_follow_target_and_sum_to_one(self):
        y = np.linspace(1,5,9)
        bank = np.column_stack((y-2,y+.5))
        weights = stack_weights(bank,y)
        np.testing.assert_allclose(weights,[.2,.8],atol=1e-9)
        np.testing.assert_allclose(bank@weights,y,atol=1e-9)

    def test_inverting_between_knots_and_conditioning_on_spin(self):
        # Two pooled pixels encode spin and spin plus inclination.
        axis = np.linspace(0,1,6)
        a,i = np.meshgrid(axis,axis,indexing="ij")
        templates = np.stack((a,a+i),axis=-1)
        basis = np.eye(400,2)
        raw = np.zeros((1,64,64))
        raw[:,12:14,12:14] = .33
        raw[:,12:14,14:16] = .74
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fit.npz"
            np.savez(path,a=axis,i=axis,low=[0,0],span=[1,90],templates=templates,
                     whitening=np.eye(2),feature_center=np.zeros(400),feature_basis=basis,
                     scale=1.,strength=1.)
            free,anchored = neural_pair(raw,np.array([.43]),path)
        np.testing.assert_allclose(free,[[.33,.41*90]],atol=1e-7)
        np.testing.assert_allclose(anchored,[[.38,.36*90]],atol=1e-7)
