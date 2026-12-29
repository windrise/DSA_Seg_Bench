"""Use only synthetic geometry and images for V14 unit tests."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v14_refine'))
from run_v14 import flags,publish
from landmark import compare, profile, rotate
from dual import _fit,transform
from arm import _measure


class MotionTest(unittest.TestCase):
    def test_slide_and_rotation_parameters(self):
        p = np.array([[.4,16.],[.34,43.]])
        fit = _fit(p,p@[2.,np.deg2rad(-3.)])
        self.assertAlmostEqual(fit['slide'],2.)
        self.assertAlmostEqual(fit['degrees'],-3.)
        for bad in (np.zeros((2,2)),np.array([[1.,3.],[2.,6.]])):
            with self.assertRaises(ValueError):
                _fit(bad,[0,0])

    def test_zero_at_fixed_point_bending(self):
        origin = np.array([0.,0.])
        hinge = np.array([12.,0.])
        axis = np.array([1.,0.])
        q = np.array([[0.,0.],[5.,0.],[33.,0.]])
        x = transform(q,axis,axis,origin,hinge,[0.,0.,3.])
        np.testing.assert_allclose(x[:2],q[:2])
        self.assertGreater(x[2,1],1.)
        np.testing.assert_allclose(rotate(x,origin,0.),x)
        np.testing.assert_allclose(transform(q,axis,axis,origin,hinge,[2.,3.,0.]),
                                   rotate(q,origin,3.)+[2.,0.])

    def test_signed_profile(self):
        y,x = np.mgrid[-28:29,-28:29]
        ref = -.04*(x*x+y*y)
        arm = -.04*((x-8)**2+y*y)
        a = profile(ref,arm,np.array([1.,0.]))
        b = profile(ref,arm,np.array([-1.,0.]))
        self.assertEqual(a['allowed'],[2.])
        self.assertEqual(b['allowed'],[-2.])
        self.assertGreater(a['zero'],.01)
        self.assertEqual(profile(ref,ref,np.array([1.,0.]))['zero'],0.)

    def test_no_wrap_and_no_invalid_axis(self):
        y,x = np.mgrid[-28:29,-28:29]
        left = -.04*((x+27)**2+y*y)
        right = -.04*((x-27)**2+y*y)
        self.assertEqual(profile(left,right,np.array([1.,0.]))['allowed'],[])
        with self.assertRaises(ValueError):
            profile(left,right,np.zeros(2))

    def test_reject_without_replacing_reference(self):
        s = compare({},[])[12]
        self.assertIsNone(s['span'])
        self.assertEqual(s['controls'],0)
        row = dict(within54=.03,within27=.005)
        model = dict(radii={12:dict(ncc=.99,boundary=False)},
                     profiles={6:dict(boundary=False,allowed=[0.,2.])})
        self.assertEqual(flags(row,model,{}),['within_branch','zero_allowed','missing_anchor'])
        with self.assertRaises(ValueError):
            publish(None,None,None,None,dict(decision={'attach':True}),{})

    def test_measured_shift_and_saturation(self):
        y,x = np.mgrid[0:65,0:65]
        ref = 100.-25*np.exp(-.5*((y-32.)/1.5)**2)
        q = np.stack(np.meshgrid(np.arange(20,28),np.arange(28,37),indexing='ij'),-1)
        for distance in (-2,2,5):
            fit = _measure(ref,np.roll(ref,distance,axis=0),q,[0.,0.],np.array([0.,1.]))
            self.assertAlmostEqual(fit['shift'],distance)
            self.assertEqual(fit['saturated'],distance==5)


if __name__=='__main__':
    unittest.main()
