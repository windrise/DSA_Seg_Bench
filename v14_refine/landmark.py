"""Match the B27 bend outside the candidate seam. Probe axial ambiguity."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from relative import direction_controls, mismatch, sections, unit

LEVEL = .01
STEP = .25
SLIP = np.arange(-6.,6.01,STEP)
RADII = (12,14,16)


def rotate(points,pivot,degrees):
    theta = np.deg2rad(degrees)
    c,s = np.cos(theta),np.sin(theta)
    return (points-pivot)@np.array([[c,s],[-s,c]])+pivot


def profile(x,y,tangent):
    """At each signed slip, allow any common 2-D translation in the search.

    Only interpolate inside the grid. Store all support, including holes.
    This is a score tolerance set, not a confidence interval.
    """
    if x.shape!=y.shape or x.ndim!=2 or not np.isclose(np.linalg.norm(tangent),1):
        raise ValueError('Invalid registration grid or tangent')
    coords = np.indices(x.shape,dtype=float)[:,None,:,:]
    q = coords+tangent[::-1,None,None,None]*SLIP[None,:,None,None]/STEP
    arm = map_coordinates(y,q,order=1,mode='constant',cval=-np.inf)
    loss = np.maximum(x.max()-x,y.max()-arm).min(axis=(1,2))
    if not np.isfinite(loss).all():
        raise ValueError('No overlapping translations')
    return dict(zero=float(loss[len(SLIP)//2]),best=float(loss.min()),
                allowed=SLIP[loss<=LEVEL].tolist(),loss=loss.tolist())


def landmark(a,p,motion):
    """Compare V13 with a gradient channel in the same coordinates.

    The exclusion radius applies to the added reference wall samples.
    The original V13 far-side profiles are unchanged.
    """
    trunk,n = sections(p[27],25,50,10,True)
    arm = sections(p[54],3,13,4)[0]
    tangent = n[::-1]*[1.,-1.]/np.linalg.norm(n)
    axis = p[54][10]-p[54][2]
    pivot = p[54][0]-10*axis/np.linalg.norm(axis)
    walls = sections(p[27],25,len(p[27]),10)[0].reshape(-1,2)
    distance = cKDTree(p[54]).query(walls)[0]
    selected = {r:walls[distance>r][None] for r in RADII}
    if any(len(q[0])<50 for q in selected.values()):
        raise ValueError('Insufficient B27 wall support')
    grid = np.arange(-7.,7.01,STEP)
    shifts = np.stack(np.meshgrid(grid,grid),-1)

    def channels(t):
        im = a[t].astype('f')
        return gaussian_filter(im,.7),np.hypot(*np.gradient(gaussian_filter(im,1.)))

    def peak(f):
        return shifts[np.unravel_index(f.argmax(),f.shape)]

    raw,edges = channels(52)
    results = {}
    for t,row in motion.items():
        if 'reject' in row:
            continue
        if int(t)==52:
            raise ValueError('Reference cannot be scored')
        im,mag = channels(int(t))
        offsets = shifts+np.asarray(row['init'])

        def corr(ref,moving,points,degrees=0):
            xy = rotate(points,pivot,degrees)+offsets[:,:,None,None,:]
            return (unit(moving,xy)*unit(ref,points)).sum(-1).mean(-1)

        x = corr(raw,im,trunk)
        y = corr(raw,im,arm)

        def detail(f):
            best = peak(f)
            region = shifts[f>=f.max()-LEVEL]@tangent
            return dict(peak=best.tolist(),ncc=float(f.max()),
                        boundary=bool(np.max(abs(best))>=7),
                        delta=float((peak(y)-best)@tangent),
                        span=float(np.ptp(region)),loss=mismatch(f,y),
                        axes=direction_controls(f,y,n))

        variants = {}
        for radius,points in selected.items():
            score = (x+2*corr(edges,mag,points))/3
            variants[radius] = detail(score)
            if radius==12:
                primary = score
        # Rotation about a hypothetical fixed point. Refit the free maximum
        # at each angle range before computing the shared-motion penalty.
        curves = {0:profile(primary,y,tangent)}
        flexible = y
        for deg in range(1,7):
            flexible = np.maximum.reduce([flexible,corr(raw,im,arm,deg),corr(raw,im,arm,-deg)])
            if deg in (3,6):
                curves[deg] = profile(primary,flexible,tangent)
                curves[deg]['boundary'] = bool(np.max(abs(peak(flexible)))>=7)
        results[t] = dict(base=detail(x),radii=variants,profiles=curves)
    return results


def compare(results,frames):
    """Score perturbations are only interpretable on compatible originals."""
    output = {}
    for r in (0,*RADII):
        rows = [results[t]['radii'][r] if r else results[t]['base'] for t in frames]
        valid = [row for row in rows if row['ncc']>=.9 and not row['boundary']]
        compatible = [row for row in valid if row['loss']<=LEVEL]
        output[r] = dict(valid=len(valid),common=len(compatible),controls=2*len(compatible),
                         span=float(np.median([row['span'] for row in valid])) if valid else None,
                         **{axis:sum(z>LEVEL for row in compatible for z in row['axes'][axis])
                            for axis in ('normal','tangent')})
    return output
