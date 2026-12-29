import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'v11_refine'))
from probes import anchors, profiles, registration, score, sample
from verify import verdict, strong, clearance
from run_v11 import baseline, FILES


class ProbeTests(unittest.TestCase):
    def test_no_ridge_on_smooth_background(self):
        y, x = np.indices((41,41), dtype=float)
        p = np.array([[20.,20.]])
        for power in range(4):
            r = score((x-20)**power, p, np.array([1,0]), 4)
            self.assertFalse(r['ridge'])
        r = score(150-30*np.exp(-((x-20)/1.6)**2), p, np.array([1,0]), 4)
        self.assertTrue(r['strict'])
        # Brighter side alone would reward a false junction.
        r = score((x-20)**2+7*x, p, np.array([1,0]), 4)
        self.assertTrue(r['mean'])
        self.assertFalse(r['strict'])

    def test_flank_control_rejects_off_center_peak(self):
        y,x = np.indices((41,41), dtype=float)
        im = 80-20*np.exp(-((x-21.5)/1.4)**2)
        r = score(im, np.array([[20.,20.]]), np.array([1,0]), 4)
        self.assertTrue(r['bilateral'])
        self.assertFalse(r['strict'])
        with self.assertRaises(ValueError):
            sample(im, np.array([[-.01,20.]]))

    def test_independent_offsets_mask_junction(self):
        up = np.array([[15.,i] for i in range(8,21)])
        out = np.array([[i,21.] for i in range(15,28)])
        pts = anchors(up,out)
        y,x = np.indices((44,44),dtype=float)
        def scene(dx, dy):
            return 150 - (y<=17)*40*np.exp(-((x-15-dx)/1.4)**2) - (
                x>=18)*25*np.exp(-((y-21-dy)/1.3)**2)
        ref = profiles(scene(0,0),pts,np.zeros(1))
        ok = np.ones(pts.shape[:2],bool)
        src = scene(-1,1)
        v = registration(ref, src, pts, ok)
        self.assertEqual([r['shift'] for r in v], [-.5,.5])
        self.assertTrue(all(r['residual'][1]<r['residual'][0] for r in v))
        src[20:22,15] = 0
        self.assertEqual(v, registration(ref, src, pts, ok))
        ok[0,0] = False
        self.assertIn('flow',registration(ref,src,pts,ok)[0]['reject'])
        self.assertIn('weak',registration(ref,src*0,pts,ok)[1]['reject'])

    def test_an_untracked_neighbour_is_not_clear(self):
        x = np.array([[10.,10.]])
        sites = {'tip':(x,np.array([1.,0.]),0)}
        arms = [{'shift':0}]
        self.assertIsNone(clearance((x,np.array([False])),sites,arms,[-4,4])['tip'])
        self.assertEqual(clearance((x,np.array([True])),sites,arms,[-4,4])['tip'],4.)

    def test_no_automatic_link_even_when_strong(self):
        self.assertFalse(strong(2,2))
        def window(split, left):
            v = dict(pair=[4]*9, forward=[4]*9, left=[left]*9, split=[split]*9)
            g = dict(frames=[1,2,3,4],strict=dict(base=v,local=v))
            return dict(screened=g, clear=g)
        for split, left, expected in [(4,0,'REVIEW_ONLY'),(0,0,'KEEP_OPEN'),(4,3,'KEEP_OPEN')]:
            d = verdict(dict(near=window(4,0), earlier=window(split,left)))
            self.assertFalse(d['attach'])
            self.assertEqual(d['state'],expected)
        with self.assertRaises(ValueError):
            verdict(dict(near=window(4,0)))

    def test_baseline_includes_subpixel_bytes_and_ancestry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for version in (8,10):
                p = root/('outputs_v'+str(version))/'observed'
                p.mkdir(parents=True)
                for name in FILES:
                    (p/name.replace('_v10','_v'+str(version))).write_bytes(b'baseline')
            self.assertEqual(len(baseline(root)),5)
            for name in FILES:
                (p/name).write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    baseline(root)
                (p/name).write_bytes(b'baseline')
