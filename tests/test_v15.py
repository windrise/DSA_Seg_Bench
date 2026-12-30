"""Synthetic wash-in, depth and publication checks without case material."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v15_refine'))
from run_v15 import KEEP, PAGE, publish, render, verify_page
from propagation import counts, crossing, density, track
from depth15 import _contrast, _measure, _probe, summarize_sweep, sweep


class WashInTests(unittest.TestCase):
    def test_consecutive_and_missing(self):
        self.assertEqual(crossing([0, 9, 0, 5, 6, 10, 10, 10, 10], .5), 20)
        self.assertEqual(crossing([8]*9, .4), 17)
        self.assertIsNone(crossing([3]*9, .4))
        self.assertIsNone(crossing([0, 8, None]+[10]*6, .3))
        self.assertIsNone(crossing([0, 8, np.nan]+[10]*6, .3))

    def test_unilateral_background(self):
        im = np.array([[20., 20., 100.]])
        pts = np.array([[[0., 0.], [1., 0.], [2., 0.]]])
        self.assertGreater(density(im, pts)[0], 0.)
        self.assertEqual(density(im, pts, 'weak')[0], 0.)
        self.assertEqual(density(im, pts, 'linear')[0], 40.)
        with self.assertRaisesRegex(ValueError, 'Off-image'):
            density(im, pts-1.)

    def test_counts_do_not_vote_on_missing(self):
        first = dict(up=17, down=17, wall=18, gap=19, near=20, far=19)
        total = counts([dict(first=first), dict(first=dict(first, near=None))])
        self.assertEqual(total['wall_near'], dict(later=1, same=0, earlier=0, missing=1))
        self.assertEqual(total['near_far']['earlier'], 1)
        self.assertEqual(total['up_down']['same'], 2)

    def test_bad_step_invalidates_descendants(self):
        def match(src, dst, *args):
            return np.array([0., 0.]), .1 if dst == 19 else .8
        with patch('propagation.coarse', side_effect=match):
            rows = track(list(range(53)), np.array([60., 60.]), 28, True)
            self.assertTrue(rows[20]['valid'])
            self.assertFalse(rows[19]['valid'])
            self.assertFalse(rows[17]['valid'])
            self.assertEqual(rows[17]['ref'], 18)
            self.assertEqual(rows[21]['ref'], 52)


class PublicationTests(unittest.TestCase):
    def test_viewer_preserves_baseline_and_escapes_data(self):
        page = '<title>DSA V14</title><span>　V14</span><section id="v14">old</section><script></script>'
        out = render(page, {'key':'</script>'})
        self.assertIn('<section id="v14">old</section>', out)
        self.assertIn('DSA V15', out)
        self.assertEqual(out.count('</script>'), 1)
        with self.assertRaises(ValueError):
            render(out, {})

    def test_geometry_and_links_must_match(self):
        buf = io.BytesIO()
        ref = np.zeros((5, 5), dtype=np.uint8)
        Image.fromarray(ref).save(buf, 'PNG')
        paths = {k:[[k, k]] for k in range(1, 174) if k != 3}
        inv = {str(k):[0, k <= 38] for k in paths}
        quality = dict(pixels=4826, lost=0, added=0)
        data = dict(quality=quality, paths=paths, branches=inv,
                    image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())
        src = 'const D='+json.dumps(data)+', $=k'
        verify_page(src, ref, paths, quality, inv)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            verify_page(src, ref, paths, quality, dict(inv, **{'54':[27, False]}))
        with self.assertRaisesRegex(ValueError, 'forest'):
            verify_page(src, ref, {**paths, 54:[[54, 55]]}, quality, inv)
        with self.assertRaisesRegex(ValueError, 'reference'):
            verify_page(src, ref+1, paths, quality, inv)

    def test_legacy_viewer_rounding_only(self):
        from run_v15 import display_path
        q = np.array([[7., 8.0000049], [9., 9.0000051]])
        original = q.copy()
        self.assertEqual(display_path(q), [[7, 8], [9, 9.00001]])
        np.testing.assert_array_equal(q, original)

    def test_read_only_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                publish(root, dict(decision=dict(KEEP, attach=True)), 'bad', lambda: True)
            with self.assertRaises(ValueError):
                publish(root, dict(decision=KEEP), 'bad', lambda: False)
            self.assertFalse(list(root.iterdir()))
            one = publish(root, dict(decision=KEEP), 'first', lambda: True)
            two = publish(root, dict(decision=KEEP), 'second', lambda: True)
            self.assertNotEqual(one, two)
            self.assertEqual((one/PAGE).read_text(), 'first')
            self.assertEqual((two/PAGE).read_text(), 'second')


class DepthTests(unittest.TestCase):
    def setUp(self):
        # Vertical trunk at x=60, horizontal arm starting at x=76.
        self.s = np.arange(101.)
        self.q = np.stack(np.meshgrid(60.-np.arange(-9, 10), self.s+10.), -1)
        self.root = np.array([76., 60.])
        self.z = np.array([2., -3.])
        self.blank = np.full((120, 120), 160, np.uint8)

    def test_oblique_intersection_and_missing_flank(self):
        probe = _probe(self.q, self.s, self.root, slope=.25, delta=1.)
        np.testing.assert_allclose(probe[:, 1, 0], [61, 60, 59])
        np.testing.assert_allclose(probe[:, 1, 1], [57.25, 57, 56.75])
        np.testing.assert_allclose(np.diff(probe[:, :, 1]), 5.)
        with self.assertRaisesRegex(ValueError, 'missing flank'):
            _probe(self.q, self.s, [76., 12.])

    def test_arm_recentering_without_trunk_signal(self):
        arm = np.stack(np.meshgrid(np.arange(78., 88.), np.arange(56., 65.), indexing='ij'), -1)
        im = self.blank.copy()
        im[58, 78:98] = 80
        row = _measure(im, {54: self.root[None]}, self.z, self.q, self.s, arm)
        self.assertEqual(row['offset'], 1.)
        self.assertAlmostEqual(row['arm'], np.log(2))
        np.testing.assert_allclose(row['bands'] + row['controls'], 0., atol=1e-12)
        self.assertGreater(row['gain'][0][0], max(row['gain2']))
        np.testing.assert_array_equal(im[58, 78:98], 80)

    def test_sweep_uses_equal_search_windows_and_recovers_shift(self):
        im = self.blank.copy()
        # Native and displaced windows each have a distinct, known peak.
        im[[59, 51, 65]] = np.array([80, 100, 120])[:, None]
        row = sweep(im, self.q, self.s, self.root, self.z, .3)
        self.assertEqual(row['peak'], 2)
        self.assertAlmostEqual(row['maximum'], np.log(2))
        np.testing.assert_allclose(row['controls'], np.log(160./np.array([100., 120.])))
        probe = _probe(self.q, self.s, self.root, delta=2.)+self.z
        np.testing.assert_allclose(_contrast(im*.5, probe), _contrast(im, probe))

    def test_injection_strength_and_leave_one_out(self):
        scan = sweep(self.blank, self.q, self.s, self.root, self.z, .4)
        gains = np.array(scan['gains'])
        self.assertTrue(np.all(np.diff(gains, axis=0) > 0))
        np.testing.assert_allclose(gains[-1], .4, atol=.01)
        frames = {str(i): dict(sweep=dict(scan, maximum=v), bands=[0, 0, 0, -v])
                  for i, v in enumerate([1., 3., 7., 100.])}
        self.assertIsNone(summarize_sweep(frames, [0]))
        result = summarize_sweep(frames, [0, 1, 2])
        self.assertEqual(result['omit_maximum'], [2., 5.])
        self.assertEqual(result['omit_bands'], [-5., -2.])
