import unittest

import numpy as np

from regression.eht_factorial import edge_refiners, ring_features, ring_projection, smooth_decode, strict_edges
from regression.eht_final import projective_fit


class FactorialTests(unittest.TestCase):
    def test_strict_edges_stay_in_fold(self):
        grid=np.array([[0,0],[2,0],[0,1],[2,1],[1,1]])
        y=np.column_stack((grid[:,0]**2,grid[:,1]*10))
        src,dst,scale,weight=strict_edges(grid,y)
        np.testing.assert_array_equal(abs(grid[dst]-grid[src]).sum(1),np.ones(4))
        change=grid[dst]-grid[src]
        for axis in range(2):
            self.assertAlmostEqual(weight[change[:,axis]==1].sum(),.5)
        self.assertTrue(np.all(scale>0))

    def test_uniform_ring(self):
        vals=ring_features(np.ones((2,64,64)))
        self.assertEqual(vals.shape,(2,10))
        for offset in (0,5):
            self.assertGreater(vals[0,offset],0)
            np.testing.assert_allclose(vals[:,offset+1:offset+3],0,atol=1e-14)
        np.testing.assert_array_equal(ring_features(np.zeros((1,64,64))),np.zeros((1,10)))

    def test_fold_projection_energy(self):
        x=np.random.default_rng(4).normal(size=(40,17))
        first,b=ring_projection(x)
        rescaled=x.copy()
        rescaled[:,-10:]*=2
        second,bb=ring_projection(rescaled)
        np.testing.assert_allclose(abs((x-first)@b),abs((rescaled-second)@bb),atol=1e-10)

    def test_auxiliary_inclination_gradient_beyond_boundary(self):
        result,grad=smooth_decode(np.array([1.2]),(.4,.8),1,2)
        self.assertTrue(np.isfinite(result).all())
        self.assertLess(grad[0],0.)

    def test_edge_step_preserves_exact_direction(self):
        grid=np.indices((4,4)).reshape(2,-1).T
        y=np.column_stack((.3+.1*grid[:,0],20+5*grid[:,1]))
        theta=y[:,0]
        f=np.column_stack((np.ones(len(y)),np.sin(theta),np.cos(theta)))
        origin,coef=projective_fit(f,theta,1e-10,1.,edge_refiners(y,grid)[0,0])
        v=f@coef
        np.testing.assert_allclose(origin+np.arctan2(v[:,0],v[:,1]),theta,atol=1e-6)
