"""Track an interior B54 strip and measure sensitivity to registration nuisance.

All coordinates xy in pixels. Diagnostic only. A fitted normal shift does not
identify a tangential translation when small local rotations are allowed.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def _sample(im, points):
    if not (np.all(np.isfinite(points)) and (points>=0).all() and
            np.all(points<=np.array(im.shape[::-1])-1)):
        raise ValueError('B54 test out of frame')
    return map_coordinates(im,[points[...,1],points[...,0]],order=1,output=float)


def _unit(profiles):
    z = profiles-profiles.mean(-1,keepdims=True)
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.)


def _direction(vec):
    if np.linalg.norm(vec)<1:
        raise ValueError('Degenerate segment')
    return vec/np.linalg.norm(vec)


def _anchor(ref,im,patch,coarse):
    """A small image NCC anchor. Imperfect: may follow a neighboring vessel."""
    target = _unit(_sample(ref,patch))
    grid = np.arange(-6.,6.1)
    xy = np.stack(np.meshgrid(grid,grid),-1)+coarse
    def response(offset):
        return (_unit(_sample(im,patch+offset[...,None,:]))*target).sum(-1)
    corr = response(xy)
    seed = xy[np.unravel_index(corr.argmax(),corr.shape)]
    res = minimize(lambda v:-response(v),seed,method='Nelder-Mead',
                   options={'xatol':.005,'initial_simplex':seed+np.array([[0,0],[0,.3],[.3,0]])})
    if not res.success or np.max(abs(res.x-coarse))>=6:
        return None
    return res.x,float(-res.fun)


def _measure(ref,im,strip,z,n):
    """Normal-only match, one common shift across all eight sections."""
    search = np.arange(-5.,5.01,.05)
    points = strip+z+search[:,None,None,None]*n
    scores = (_unit(_sample(im,points))*_unit(_sample(ref,strip))).sum(-1)
    k = scores.mean(1).argmax()
    return dict(shift=float(search[k]),corr=float(scores[k].mean()),
                halves=[float(search[s.mean(1).argmax()]) for s in np.split(scores,2,axis=1)],
                saturated=bool(k==0 or k==len(search)-1))


def arm_check(a,p,motion):
    """Input motion = V13 relative(a,p,ids). Return native JSON values."""
    axis = _direction(p[54][10]-p[54][2])
    tangent = _direction(p[27][48]-p[27][28])
    n = axis[::-1]*[-1.,1.]
    projection = float(n@tangent)
    arm = gaussian_filter1d(p[54],1,axis=0)[3:11]
    strip = arm[:,None,:]+np.arange(-4.,4.1)[:,None]*n
    ref = gaussian_filter(a[52].astype('f'),.7)
    patches = {}
    for key,center,w in [('tip',p[27][-1],6),('tipWide',p[27][-1],8),
                          ('far',p[27][41]+[-3.,4.],8),('farWide',p[27][41]+[-3.,4.],10)]:
        patch = np.stack(np.mgrid[-w:w+1,-w:w+1],-1).reshape(-1,2)+center
        patches[key] = patch[cKDTree(p[54]).query(patch)[0]>=8]
    rows = {}
    for t,row in motion.items():
        if 'reject' in row:
            continue
        t = int(t)
        if t==52:
            raise ValueError('No reference leakage')
        z = np.asarray(row['init'])
        im = gaussian_filter(a[t].astype('f'),.7)
        baseline = _measure(ref,im,strip,z,n)
        controls = {}
        for key,dist,deg in [('slide',2,0),('small',1,0),('rotate',0,3)]:
            controls[key] = []
            for sign in (-1,1):
                pivot = p[54][0]-10*axis+z
                # Center the local buffer on the strip to cover all its samples.
                center = np.floor(arm.mean(0)+z).astype(int)
                gy,gx = np.mgrid[-20:21,-20:21]
                xy = np.stack((gx,gy),-1)+center
                theta = np.deg2rad(deg*sign)
                c,s = np.cos(theta),np.sin(theta)
                source = (xy-pivot-tangent*dist*sign)@np.array([[c,-s],[s,c]])+pivot
                crop = gaussian_filter(_sample(a[t],source).astype('f'),.7)
                hit = _measure(ref,crop,strip,z-center+20,n)
                hit['change'] = hit['shift']-baseline['shift']
                controls[key].append(hit)
        anchors = {}
        for name,q in patches.items():
            fit = _anchor(ref,im,q,z)
            if fit is None:
                continue
            offset,ncc = fit
            test = _measure(ref,im,strip,offset,n)
            if ncc>=.9 and test['corr']>=.9 and not test['saturated']:
                anchors[name] = dict(offset=offset.tolist(),ncc=ncc,**test)
        rows[t] = dict(original=baseline,controls=controls,anchors=anchors)
    summary = {}
    for key in ('slide','small','rotate'):
        delta = [sign*hit['change'] for row in rows.values()
                 for sign,hit in zip((-1,1),row['controls'][key])
                 if not row['original']['saturated'] and not hit['saturated']]
        summary[key] = dict(total=len(delta),over_half=sum(x>.5 for x in delta),
                            range=[min(delta),max(delta)] if delta else [])
    valid = [t for t,row in rows.items() if len(row['anchors'])==len(patches)]
    reversal = []
    for t in valid:
        values = [x['shift'] for x in rows[t]['anchors'].values()]
        if min(values)<-.025 and max(values)>.025:
            reversal.append(t)
    return dict(projection=projection,rows=rows,controls=summary,
                valid=valid,reversal=reversal)
