"""Analytic geometry checks; these fixtures are not experimental data."""
import unittest
import numpy as np
from utils.action_features import geometry,sample_features


class ActionFeatureTests(unittest.TestCase):
    def setUp(self):
        self.points=np.zeros((35,33,3));self.usable=np.ones((35,33),bool)
        for hip,knee,ankle,shoulder,elbow in [(23,25,27,11,13),(24,26,28,12,14)]:
            side=-.2 if hip==23 else .2
            self.points[:,hip]=[side,1,0];self.points[:,knee]=[side,.5,0];self.points[:,ankle]=[side,0,0]
            self.points[:,shoulder]=[side,1.5,0];self.points[:,elbow]=[side,1.2,0]

    def test_straight_symmetric_static_pose(self):
        values,valid=geometry(self.points,self.usable,25)
        np.testing.assert_allclose(values[:,:2],np.pi,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(values[:,2],0,atol=1e-7)
        np.testing.assert_allclose(values[:,3],.8,atol=1e-6)
        np.testing.assert_allclose(values[1:,9],0,atol=1e-7)

    def test_missing_joint_not_fabricated_angle(self):
        self.usable[:,25]=False
        values,valid=geometry(self.points,self.usable,25)
        self.assertFalse(valid[:,0].any());self.assertFalse(valid[:,2].any())
        self.assertTrue((values[:,0]==0).all())

    def test_translation_scale_invariance(self):
        first,_=geometry(self.points,self.usable,25)
        second,_=geometry(self.points*2+np.array([8,4,3]),self.usable,25)
        np.testing.assert_allclose(first,second,rtol=1e-6,atol=1e-6)

    def test_frame_shape_support(self):
        features=sample_features(self.points,self.usable,25,[(0,1.16)])
        self.assertEqual(features.shape,(1,30,20));self.assertTrue(np.isfinite(features).all())
