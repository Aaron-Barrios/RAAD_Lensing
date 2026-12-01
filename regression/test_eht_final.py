import unittest

import numpy as np

from regression.eht_final import (angle, correction, covariance, directional_folds, gp,
                                  image_views, physical, projective_fit, projective_predict)


class FinalInverseTests(unittest.TestCase):
    def test_physical_channels_round_trip(self):
        y = np.column_stack((np.linspace(.01,.995,19),np.linspace(.1,89.9,19)))
        for axis in range(2):
            for ch in range(3):
                np.testing.assert_allclose(physical(angle(y,axis,ch),axis,ch),y[:,axis],atol=1e-8)

    def test_projective_direction_with_variable_length(self):
        theta=np.linspace(.1,1.,40)
        radius=1+.2*np.cos(3*theta)
        f=np.column_stack((np.ones(len(theta)),radius*np.sin(theta),radius*np.cos(theta)))
        origin,coef=projective_fit(f,theta,1e-11,1e-7)
        prediction=projective_predict(f,origin,coef,0,0)
        np.testing.assert_allclose(prediction,theta,atol=1e-5)

    def test_kernel_coverage_vanishes_at_distance(self):
        k=covariance(np.array([[0.,1.],[1.,0.]]),"matern",.5)
        c,l=gp(k,np.array([[1.],[2.]]),1e-9)
        np.testing.assert_allclose(correction(k,c,l),[[1.],[2.]],atol=1e-7)
        np.testing.assert_equal(correction(np.zeros((1,2)),c,l),[[0.]])

    def test_distinct_corner_holdouts(self):
        grid=np.indices((9,9)).reshape(2,-1).T
        folds=list(directional_folds(grid))
        for inside,outside,corner in folds:
            self.assertTrue(np.array_equal(inside,~outside))
            self.assertEqual(np.count_nonzero(corner),9)
        self.assertTrue((np.sum([f[2] for f in folds],axis=0)<=1).all())

    def test_invalid_pixels(self):
        with self.assertRaises(ValueError):
            image_views(np.full((1,64,64),np.nan),1.)
