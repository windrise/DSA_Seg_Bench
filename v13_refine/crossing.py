"""Is a coherent dark streak visible across B27 at the height of B54?

Use equal signed distances from the moving trunk for the target and its
flanks. Never splice optimal probe offsets across different radial bands.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from search import move, need, normal, sample

BANDS = [(8,9),(5,7),(2,4),(-1,1),(-4,-2)]
RADII = np.arange(-4.,9.1,.5)
OFFSETS = np.arange(-1.,1.1,.5)
SLOPES = [i/20 for i in range(-3,4)]
THRESHOLD = 2.


def coherent(scores):
    """Last two axes: displacement and zone. Entire tested path must pass."""
    need(scores.shape[-1]==len(BANDS) and np.isfinite(scores).all(), 'Missing band')
    return scores.min(-1).max(-1)


def probes(path, valid, origin, beta):
    u = gaussian_filter1d(path,2.,axis=0)
    n = normal(u)
    closest = np.linalg.norm(origin-u,axis=1).argmin()
    if np.dot(n[closest],origin-u[closest]) < 0:
        n = -n
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(u,axis=0),axis=1))]
    need(len(arc)>49 and np.all(np.diff(arc)>0), 'Invalid B27 chart')
    def point(s):
        def interp(v):
            return np.stack([np.interp(s,arc,c) for c in v.T],-1)
        return interp(u) + interp(n)*RADII[:,None,None]
    # (radius, dense along-trunk sample, xy)
    grid = np.arange(arc[18],arc[49],.1)
    xy = point(grid)-origin
    h = xy[...,1]-beta*xy[...,0]
    err = abs(h[None]-OFFSETS[:,None,None])
    s = grid[err.argmin(-1)][...,None] + np.array([-4.,0.,4.])
    ok = np.interp(s,arc,valid.astype(float),left=0,right=0)>.999
    good = (err.min(-1)<.1)&ok.all(-1)
    # No interpolation over a gap between the centre and either flank.
    for gap in arc[~valid]:
        good &= (s[...,0]>gap)|(s[...,2]<gap)
    return point(s),good


def bands(values):
    delta = np.minimum(values[...,0],values[...,2])-values[...,1]
    return np.stack([delta[..., (RADII>=lo)&(RADII<=hi)].mean(-1)
                     for lo,hi in BANDS],-1)


def calibrate(im,xy,origin):
    """Pixel-domain additive controls on the local image, with fixed tracking.

    Blur and interpolation are linear. Sample the unit dark line separately
    and subtract its response before taking the weaker of the two flanks.
    """
    obs = sample(im,xy)
    lo = np.floor(xy.min(axis=(0,1,2))).astype(int)-6
    hi = np.ceil(xy.max(axis=(0,1,2))).astype(int)+6
    yy,xx = np.mgrid[lo[1]:hi[1],lo[0]:hi[0]]
    shift = {}
    for dy in (-1,0,1):
        kernel = np.exp(-.5*((yy-origin[1]-dy)/1.5)**2)
        unit = sample(gaussian_filter(kernel,.7),xy-lo)
        shift[dy] = {k:float(coherent(bands(obs-k*unit))) for k in (4,8,12,16)}
    return shift


def cross_section(a,get,p,rows,frames):
    out = {}
    for t in [52]+frames:
        b,valid = move(p[27],t,get)
        z,v = move(p[54][:1],t,get)
        origin = z[0]+[0.,rows[t]['arms'][1]['shift']]
        im = gaussian_filter(a[t].astype('f'),.7)
        row = dict(origin=origin.tolist(), slopes={}, eligible=False)
        out[t] = row
        if not v[0] or rows[t]['rejected']:
            continue
        for beta in SLOPES:
            xy,mask = probes(b,valid,origin,beta)
            # Same five offsets available for both raw and injected trials.
            if not mask.all():
                continue
            scores = bands(sample(im,xy))
            row['slopes'][str(beta)] = float(coherent(scores))
            if beta==0:
                row.update(eligible=True,zones=scores[2].tolist(),
                           points=[xy[2,np.argmin(abs(RADII-(lo+hi)/2)),1].tolist()
                                   for lo,hi in BANDS],
                           controls=calibrate(im,xy,origin))
    ids = [t for t in frames if out[t]['eligible']]
    return dict(bands=BANDS,threshold=THRESHOLD,frames=ids,rows=out,
                medians=np.median([out[t]['zones'] for t in ids],0).tolist() if ids else [],
                positive=[t for t in ids if out[t]['slopes']['0.0']>THRESHOLD],
                recovery={k:[sum(out[t]['controls'][dy][k]>THRESHOLD for t in ids)
                             for dy in (-1,0,1)] for k in (4,8,12,16)})
