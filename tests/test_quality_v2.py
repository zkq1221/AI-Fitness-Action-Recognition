"""Test explicit masking and rejection, rather than forcing uncertain joints to pass."""
import unittest
import numpy as np
from utils.quality_v2 import prepare


class VisibleChainTests(unittest.TestCase):
    def fixture(self):
        return {'positions':np.ones((40,33,3)), 'visibility':np.ones((40,33)),
                'image_points':np.full((40,33,2),.5), 'fps':np.array(25.)}

    def test_far_side_mask_and_raw_preservation(self):
        raw=self.fixture()
        raw['visibility'][:,16]=0
        before=raw['positions'].copy()
        points,valid,mask,_=prepare(raw,True)
        self.assertTrue(valid.all())
        self.assertFalse(mask[:,16].any())
        np.testing.assert_array_equal(points[:,16],0)
        np.testing.assert_array_equal(raw['positions'],before)
        np.testing.assert_allclose(points[:,15],1,rtol=1e-6,atol=1e-7)

    def test_both_sides_missing_rejected(self):
        raw=self.fixture(); raw['visibility'][:,[15,16]]=0
        with self.assertRaises(ValueError): prepare(raw)

    def test_long_missing_detection_rejected(self):
        raw=self.fixture(); raw['positions'][:3]=np.nan
        with self.assertRaises(ValueError): prepare(raw)

    def test_short_gap_only_bounded(self):
        raw=self.fixture(); raw['visibility'][10:12,16]=0
        raw['visibility'][:2,16]=0
        points,valid,mask,_=prepare(raw)
        self.assertTrue(mask[10:12,16].all())
        self.assertFalse(mask[:2,16].any())


if __name__=='__main__': unittest.main()
