"""Geometry, support gates and preview separation on synthetic inputs."""
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT / d) for d in ('v6_time','v7_local','v8_refine')]
from inlet import dual, NEAR, OTHER, corridor
from junction import refine54
from forest import revise, raster


class TestLocalRefinement(unittest.TestCase):
    def test_both_windows_required(self):
        times=np.array(NEAR+OTHER)
        self.assertTrue(dual(np.ones(len(times)), times))
        self.assertFalse(dual(np.where(np.isin(times,NEAR),-1.,1.),times))
        self.assertFalse(dual(np.ones(len(NEAR)+2),np.array(NEAR+OTHER[:2])))
        self.assertFalse(dual(np.zeros(len(times)), times))

    def test_subpixel_arm(self):
        y,x=np.indices((40,40))
        image=((y-15.32)**2).astype(float)
        line=np.stack((np.arange(10,22),np.full(12,15)),axis=1)
        before=line.copy()
        q=refine54(image,line)
        np.testing.assert_allclose(q[:8,1],15.32,atol=.01)
        np.testing.assert_array_equal(np.rint(q),before[1:])
        np.testing.assert_array_equal(q[8:],before[9:])
        np.testing.assert_array_equal(line,before)

    def test_flat_image(self):
        line=np.array([[i,18] for i in range(15)])
        np.testing.assert_array_equal(refine54(np.zeros((40,40)),line),line[1:])

    def test_never_introduce_a_parent(self):
        p={134:[[24,15],[24,16]],54:[[24,16],[24,17],[25,17]],
           70:[[19,29],[18,29],[17,30],[16,30]],53:[[30,30],[30,31]]}
        p={k:np.array(q) for k,q in p.items()}
        rows={k:dict(branch_id=k,parent_branch_id=134 if k==54 else 0,
                     from_node_id=2*k,to_node_id=2*k+1) for k in p}
        g=rows,p,raster(p)
        for preview in (False,True):
            tab,q,mask=revise(g,preview)
            self.assertEqual(tab[70]['parent_branch_id'],0)
            self.assertEqual(tab[54]['parent_branch_id'],0)
            self.assertEqual(int(mask.sum()-g[2].sum()),2 if preview else 0)
            np.testing.assert_array_equal(q[70][-4:],p[70])
            np.testing.assert_array_equal(q[134],p[134])
            self.assertFalse((g[2]&~mask).any())
        self.assertEqual(rows[54]['parent_branch_id'],134)
        self.assertEqual(len(p[70]),4)

    def test_reject_wrong_trunk_geometry(self):
        with self.assertRaises(ValueError):
            corridor({70:np.array([[20,21],[19,21],[18,22],[17,22]]),53:np.array([[10,20],[11,21]])})
