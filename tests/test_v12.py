import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v12_refine'))
from curves import bank, choose, margins, paired, prefixes, null_control, response
from search import correlation


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.out = np.column_stack([np.arange(30.,42.), np.full(12,30.)])

    def test_fixed_start_and_straight_control(self):
        q,n,a,k = bank(self.out)
        self.assertEqual(q.shape,(897,23,2))
        np.testing.assert_allclose(q[:,0], np.tile(self.out[0],(len(q),1)))
        np.testing.assert_allclose(q[k,:,1], 30.)
        np.testing.assert_allclose(a[k], 0.)
        np.testing.assert_allclose(np.linalg.norm(n,axis=-1), 1.)

    def test_no_cross_frame_splicing(self):
        x = np.ones((2,23))
        x[0,3] = -1
        x[1,4] = -1
        np.testing.assert_array_equal(prefixes(x)[:,:2],[[1,-1],[1,-1]])
        self.assertFalse((prefixes(x)[:,1:] > 0).any())

    def test_no_held_out_reselection(self):
        ref = np.ones((9,2,11))
        ref[:,1] = .7
        indices = choose(ref,np.zeros((2,23)))
        np.testing.assert_array_equal(indices,np.zeros(11))
        vals = np.ones((8,2,9,2,11))
        vals[4:6,1,:,0] = -1
        counts,good = paired(vals,list(range(4)),list(range(4,8)))
        self.assertTrue(good[:,1].all())
        self.assertFalse(good[:,indices,range(11)].any())
        self.assertEqual(counts[1,1,4,0,0],2)
        with self.assertRaises(ValueError):
            paired(vals,[0,1,2],[2,3,4])

    def test_rounded_end_is_a_false_positive_control(self):
        q,n,_,k = bank(self.out)
        null = null_control(q[[k]],n[[k]],self.out)
        self.assertTrue(any(v['nominal'][0][2]>0 for v in null))
        self.assertTrue(all(v['nominal'][0][2]<3 for v in null))

    def test_flat_profile_and_bounds(self):
        q,n,_,k = bank(self.out)
        im = np.ones((60,60))
        self.assertFalse((margins(im,q[[k]],n[[k]])>0).any())
        with self.assertRaises(ValueError):
            response(im,q[k]-30,n[k],4)

    def test_small_lag_set_or_constant_has_no_correlation(self):
        self.assertIsNone(correlation([1,2],[1,2]))
        self.assertIsNone(correlation([1,2,3],[1,1,1]))
        self.assertAlmostEqual(correlation([1,2,3],[3,2,1]),-1.)
