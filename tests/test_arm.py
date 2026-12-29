import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v10_refine"))
from refine import propose, combine, summarize, accepted


class ArmTest(unittest.TestCase):
    @staticmethod
    def sample():
        path=np.array([[16,i] for i in range(5,18)] + [[17,17],[17,18],[17,19],[17,20]])
        y,x=np.indices((35,35))
        return (x-15.5)**2, path

    def test_moves_only_interior_preserving_all_steps(self):
        im,p=self.sample()
        original = p.copy()
        f,rows = propose(im,p)
        np.testing.assert_array_equal(original,p)
        np.testing.assert_array_equal(np.rint(f),p)
        np.testing.assert_array_equal(f[[0,-1]],p[[0,-1]])
        np.testing.assert_array_equal(f[:,1],p[:,1])
        self.assertTrue(all(v[3]<0 for v in rows))
        self.assertEqual(f[-4,0]-f[-5,0],1.)
        np.testing.assert_array_equal(f[:-5],p[:-5])
        self.assertLessEqual(np.max(abs(f-p)),.450001)

    def test_flat_or_unbounded_slope_stays_put(self):
        im,p=self.sample()
        for flat in (np.zeros_like(im),np.indices(im.shape)[1]):
            np.testing.assert_array_equal(propose(flat,p)[0],p)

    def test_each_row_has_equal_weight(self):
        self.assertAlmostEqual(combine(np.array([1.,3.,8.]),[[0,1],[2]]),5.)

    def test_invalid_grid_or_bounds(self):
        im,p=self.sample()
        with self.assertRaises(ValueError):
            propose(im,p,.5)
        with self.assertRaises(ValueError):
            propose(im,p[::-1])
        with self.assertRaises(ValueError):
            propose(im,p-[15,0])

    def test_a_single_bad_window_or_method_blocks_edits(self):
        x=np.zeros((6,3,9,2))
        x[:,1,:,0]=-1
        x[:,1,:,1]=2
        pass_row=summarize(x)
        w={i:pass_row for i in range(4)}
        self.assertTrue(accepted([w,w]))
        for fail in [summarize(x[:2]), summarize(-x),summarize(x*0)]:
            self.assertFalse(accepted([w,{**w,3:fail}]))
        self.assertFalse(accepted([w]))

    def test_no_automatic_link_and_no_shift_after_failed_window(self):
        from run_v10 import localize
        from refine import interval_evidence
        import copy
        im,p=self.sample()
        arm={'134':p.tolist(),'54':[[1,2],[2,3]]}
        x=np.zeros((4,3,9,2))
        x[:,1,:,0]=-1
        x[:,1,:,1]=2
        def part(label):
            q,rows=propose(im,p,segment=label)
            return dict(changes=rows,candidate=q.tolist(),apply_subpixel=False,
                        attach=False,windows={s:dict(metrics={i:summarize(a) for i in range(4)})
                                              for s,a in [('near',x),('earlier',-x)]})
        r=part('end')
        r['upper']=part('upper')
        self.assertTrue(interval_evidence(r)['windows']['near']['prefer_trial'])
        self.assertFalse(interval_evidence(r)['windows']['earlier']['prefer_trial'])
        chosen,preview=localize(arm,r)
        self.assertEqual(chosen,arm)
        self.assertEqual(str(chosen),str(arm))
        self.assertNotEqual(preview,arm['134'])
        for field in ['attach','apply_subpixel']:
            bad=copy.deepcopy(r)
            bad[field]=True
            with self.assertRaises(ValueError):
                localize(arm,bad)
