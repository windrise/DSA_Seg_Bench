"""Blinded curve selection. Coordinates are floating-point (x, y) in pixels."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

SETTINGS = [(sigma, width) for sigma in (.4, .7, 1.1) for width in (3, 4, 5)]
D = np.arange(0, 11.01, .5)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def bank(out):
    """Project distance onto the incoming tangent, with normal offsets at four knots."""
    need(len(out) >= 8 and np.all(np.diff(out[:8, 0]) > 0), 'Unexpected B54 start')
    slope = np.polyfit(*out[:8].T, 1)[0]
    t = np.array([-1., -slope])/np.hypot(1., slope)
    h = np.mgrid[-1:1.01:.5, -2:2.01:.5, -3:3.01:.5, -4:4.01:.5].reshape(4, -1)
    zero = np.zeros(h.shape[1])
    spl = CubicSpline([0,3,6,9,11], np.vstack((zero,h)), axis=0,
                      bc_type=((1,zero), 'natural'))
    v, acc = spl(D, 1).T, spl(D, 2).T
    keep = (abs(v).max(1)<1.1) & (abs(acc).max(1)<.48)
    n = t[::-1]*[1.,-1.]
    paths = out[0]+t*D[:,None]+spl(D).T[keep,:,None]*n
    tangent = t+v[keep,:,None]*n
    normals = tangent[...,::-1]*[1.,-1.]/np.linalg.norm(tangent,axis=-1,keepdims=True)
    straight = np.flatnonzero((h[:,keep]==0).all(0))
    need(len(straight)==1, 'No unique straight control')
    return paths, normals, acc[keep], int(straight[0])


def sample(im, xy):
    need(np.isfinite(xy).all() and np.all(xy>=0) and
         np.all(xy <= np.array(im.shape[::-1])-1), 'Out of view')
    return map_coordinates(im, [xy[...,1], xy[...,0]], order=1, output=float)


def response(im, q, n, w):
    """The weaker flank AND the margin over off-centre fourth differences."""
    grid = np.array([0,-2,2])[:,None] + w*np.array([-1,-.5,0,.5,1])
    u, ix = np.unique(grid.ravel(), return_inverse=True)
    y = sample(im, q[...,None,:]+n[...,None,:]*u[:,None])[...,ix.reshape(3,5)]
    diff = y-y[...,2:3]
    contrast = np.minimum(diff[...,0,0],diff[...,0,4])
    k = (4*(diff[...,1]+diff[...,3])-diff[...,0]-diff[...,4])/6
    return np.minimum(contrast,k[...,0]-np.maximum(0,k[...,1:].max(-1)))


def prefixes(m):
    """d=1,1.5,...,k must all pass in the SAME frame and curve."""
    return np.minimum.accumulate(m[...,2:],axis=-1)[...,::2]


def margins(image, q, n, settings=SETTINGS):
    images = {s:gaussian_filter(image.astype('f'), s) for s,_ in settings}
    return np.stack([prefixes(response(images[s], q, n, w)) for s,w in settings])


def choose(ref, acceleration):
    """Independent reference-only winner for each distance. Never splice winners."""
    penalty = np.cumsum(acceleration**2, axis=-1)[:,2::2]/np.arange(3,24,2)
    return (np.median(ref,axis=0)-4*penalty).argmax(axis=0)


def paired(values, near, earlier, threshold=0):
    # frames x correction modes x settings x curves x prefix lengths
    need(min(len(near),len(earlier))>=3 and not set(near)&set(earlier),
         'Two disjoint windows with at least three frames needed')
    counts = np.stack([(values[win] > threshold).sum(axis=0) for win in (near,earlier)])
    passed = (counts[0]*3>=2*len(near)) & (counts[1]*3>=2*len(earlier))
    return counts, passed.all(0)


def null_control(q,n,out):
    """Rounded end, no extension. A counterexample, not an anatomical model."""
    xy0 = np.floor(q.min(axis=(0,1))).astype(int)-18
    xmax,ymax = np.ceil(q.max(axis=(0,1))).astype(int)-xy0+20
    grid = np.indices((ymax,xmax))[::-1].transpose(1,2,0)
    dist = cKDTree(out-xy0).query(grid)[0]
    results = []
    for sd in (1.25,1.75,2.25):
        simulated = 112-34*np.exp(-.5*(dist/sd)**2)
        v = margins(simulated, q-xy0, n)
        results.append(dict(sigma=sd, positive=(v>0).sum(0).tolist(),
                            nominal=v[4].tolist()))
    return results
