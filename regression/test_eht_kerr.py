"""Checks for continuous physical inversion and evaluation of independent rays."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from . import eht_kerr as model
from .eht_kerr_operator import RAY
from torch.cuda.jiterator import _create_jit_fn


class KerrTests(unittest.TestCase):
    def test_subknot_coordinates_are_continuous(self):
        ang=np.linspace(.1,1.4,13)
        inc=np.linspace(.05,1.5,15)
        s,t=np.meshgrid(ang,inc,indexing="ij")
        template=np.stack((s,t),axis=2)
        basis=np.eye(model.columns(1).sum())
        fitted=dict(dim=1,ang=ang,inc=inc,template=template,basis=basis,offset=np.zeros(2))
        q=np.array([[.7654,.8765],[.421,.653]])
        observed=np.zeros((2,24,24))
        observed[:,model.columns(1)]=q
        np.testing.assert_allclose(model.invert(observed,fitted),model.labels(q),atol=1e-8,rtol=0)

    def test_empty_prediction_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text('{"choices": {}}')
            estimates = model.predict(np.empty((0, 64, 64)), folder)
            self.assertEqual(estimates.shape, (0, 2))
            self.assertEqual(estimates.dtype, np.dtype(float))
            with self.assertRaises(ValueError):
                model.predict(np.empty((0, 63, 64)), folder)

    def test_image_transform_is_independent_per_example(self):
        batch=np.random.default_rng(2).random((4,64,64))
        np.testing.assert_array_equal(model.coeffs(batch[::-1]),model.coeffs(batch)[::-1])
        with self.assertRaises(ValueError):
            model.coeffs(batch*np.nan)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA physical operator")
    def test_face_on_quadrature_has_rotational_symmetry(self):
        kernel=_create_jit_fn(RAY)
        def gpu(arr):
            return torch.as_tensor(arr,dtype=torch.float32,device="cuda")
        a,inc,isco=gpu(.5),gpu(0.),gpu(4.2330025)
        x,y=gpu([3.,4.,-3.,-4.]),gpu([4.,-3.,-4.,3.])
        flux=kernel(a,inc,x,y,isco).cpu().numpy()
        self.assertGreater(flux.min(),0.)
        np.testing.assert_allclose(flux,np.full(4,flux.mean()),rtol=3e-5)
