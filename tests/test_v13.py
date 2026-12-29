"""Synthetic V13 tests. None depend on private cine, images or annotations."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v13_refine'))
from run_v13 import publish
from crossing import coherent, bands, probes, calibrate
from exit_fan import _response, _qualified, exit_fan, refit
from relative import coarse, direction_controls, mismatch


class CrossingTest(unittest.TestCase):
    def test_same_offset_across_zones(self):
        s = np.full((5,5),5.)
        np.fill_diagonal(s,-1.)
        self.assertEqual(coherent(s),-1.)
        s[2,2] = 4.
        self.assertEqual(coherent(s),4.)
        s[2,2] = np.nan
        with self.assertRaises(ValueError):
            coherent(s)

    def test_calibrated_dark_line_and_invalid_track(self):
        path = np.c_[np.full(64,40.),np.arange(20.,84.)]
        valid = np.ones(64,bool)
        origin = np.array([60.,52.])
        xy,ok = probes(path,valid,origin,0.)
        self.assertTrue(ok.all())
        self.assertTrue(np.allclose(xy[2,:,1,1],52.,atol=.1))
        self.assertEqual(coherent(bands(np.zeros(xy.shape[:-1]))),0.)
        injected = calibrate(np.full((100,100),100.),xy,origin)
        self.assertTrue(all(row[12]>row[4]>2 for row in injected.values()))
        valid[31] = False
        self.assertFalse(probes(path,valid,origin,0.)[1].any())

    def test_reference_and_two_distinct_windows(self):
        x = np.ones((9,3),bool)
        x[0,0]=False
        x[1:3,1]=False
        x[[3,6],2]=False
        np.testing.assert_array_equal(_qualified(x),[False,False,True])
        with self.assertRaises(ValueError):
            exit_fan(None,None,None,[1,2,3,4],[4,5,6,7])

    def test_faint_slope_is_not_a_ridge(self):
        x = np.arange(-6.,7.)
        self.assertLessEqual(_response(60+x),0.)
        self.assertEqual(_response(np.zeros_like(x)),0.)
        self.assertGreater(_response(100-20*np.exp(-.5*(x/1.7)**2)),0.)

    def test_unreliable_frames_not_filled(self):
        motion = {i:dict(reject='coarse') for i in range(8)}
        data = refit(None,None,motion,range(4),range(4,8))
        self.assertTrue(data['unavailable'])
        self.assertEqual(data['groups'],[[],[]])

    def test_tangential_ambiguity(self):
        y,x = np.mgrid[-10:11,-10:11]
        f = -.01*y*y
        self.assertEqual(mismatch(f,f),0.)
        result = direction_controls(f,f,np.array([0.,1.]))
        self.assertTrue(all(v>.01 for v in result['normal']))
        self.assertEqual(result['tangent'],[0.,0.])

    def test_coarse_shift_sign(self):
        image = np.random.default_rng(77).normal(size=(130,130))
        delta,score = coarse(image,np.roll(image,(6,-4),axis=(0,1)),[65,65],20,15)
        np.testing.assert_allclose(delta,[-4,6],atol=.08)
        self.assertGreater(score,.99)

    def test_no_connection_write(self):
        with self.assertRaises(ValueError):
            publish(None,None,None,None,dict(decision=dict(state='KEEP_OPEN',attach=True,edit=False)))


if __name__=='__main__':
    unittest.main()
