"""Separate a B27-axis translation from in-plane B54 rotation.

First-order, rigid-arm sensitivity test. Two normal observations give exactly
two constraints; independent bending, other motion and pivot error can alias.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from landmark import rotate
from arm import _direction, _sample, _measure


def _fit(H, signal):
    magnitude = np.linalg.norm(H,axis=0)
    if not np.isfinite(H).all() or np.min(magnitude)<1e-8 or np.linalg.cond(H/magnitude)>20:
        raise ValueError('Degenerate arm geometry')
    distance,theta = np.linalg.solve(H,signal)
    return dict(slide=float(distance),degrees=float(np.rad2deg(theta)))


def transform(points,axis,tangent,pivot,hinge,params):
    """First bend around a distal hinge, then rotate the arm, then slide."""
    slide,angle,bend = params
    weight = np.clip(.5+((points-hinge)@axis)*.1,0.,1.)[...,None]
    flexed = points+weight*(rotate(points,hinge,bend)-points)
    return rotate(flexed,pivot,angle)+slide*tangent


def matcher(ref,p,arm,axis,tangent,pivot):
    # Avoid the B15 crossing. Retain signed in-plane texture in both strips.
    q = arm[np.r_[3:16,28:39],None,:]+axis[::-1]*[-1.,1.]*np.arange(-4.,4.1)[:,None]

    def normalized(img,xy):
        values = _sample(img,xy)
        return (values-values.mean())/max(1.,values.std())

    target = normalized(ref,q)
    bounds = np.array([6.,8.,9.])

    def fit(img,offset):
        def residual(params):
            xy = transform(q,axis,tangent,pivot,p[54][12],params)
            return (normalized(img,xy+offset)-target).ravel()
        result = least_squares(residual,np.zeros(3),bounds=(-bounds,bounds),
                               loss='soft_l1',f_scale=.3,max_nfev=40)
        score = float(1.-.5*np.mean(result.fun**2))
        return dict(slide=float(result.x[0]),angle=float(result.x[1]),
                    bend=float(result.x[2]),score=score,
                    valid=bool(result.success and score>=.8 and
                               np.all(np.abs(result.x)<bounds-.01)))
    return fit


def dual_check(a,p,motion,arm_report):
    """Pass arm_check output in memory. All motions in xy, degrees, pixels."""
    arm = gaussian_filter1d(p[54],1,axis=0)
    axis = _direction(p[54][10]-p[54][2])
    t = _direction(p[27][48]-p[27][28])
    pivot = p[54][0]-10*axis
    ref = gaussian_filter(a[52].astype('f'),.7)
    match = matcher(ref,p,arm,axis,t,pivot)
    strips,terms = [],[]
    for i in (3,30):
        path = arm[i:i+8]
        b = _direction(path[-1]-path[0])
        n = b[::-1]*[-1.,1.]
        strips.append((path[:,None,:]+np.arange(-4.,4.1)[:,None]*n,n))
        terms.append([n@t,(path.mean(0)-pivot)@b])
    H = np.asarray(terms)

    def read(im,z):
        hits = [_measure(ref,im,q,z,n) for q,n in strips]
        return dict(normal=[h['shift'] for h in hits],corr=[h['corr'] for h in hits],
                    usable=all(h['corr']>=.8 and not h['saturated'] for h in hits))

    rows = {}
    tests = dict(shift=(2,0),rotation=(0,3),same=(2,3),opposite=(2,-3),
                 bend=(0,0),opposing_bend=(0,3),local_shift=(2,0),local_bend=(0,3))
    for frame,data in arm_report['rows'].items():
        z = np.asarray(motion[frame]['init'])
        raw = a[int(frame)]
        im = gaussian_filter(raw.astype('f'),.7)
        clean = read(im,z)
        clean['pixel'] = match(im,z)
        row = dict(clean=clean,controls={},anchors={},pixels={})
        rows[frame] = row
        if not clean['usable']:
            continue
        for key,measurement in data['anchors'].items():
            fit = read(im,np.asarray(measurement['offset']))
            row['pixels'][key] = match(im,np.asarray(measurement['offset']))
            if fit['usable']:
                fit.update(_fit(H,fit['normal']))
                row['anchors'][key] = fit
        # Rotate and translate only the source used by the B54 matcher.
        # The crop follows the same fixed coarse estimate in every trial.
        center = np.floor(arm[20]+z).astype(int)
        gy,gx = np.mgrid[-43:44,-43:44]
        xy = np.stack((gx,gy),-1)+center
        radius = cKDTree(p[54]+z).query(xy)[0]
        taper = np.clip((7.-radius)/4.,0.,1.)[...,None]
        for name,(distance,degrees) in tests.items():
            trials = []
            for sign in (-1,1):
                theta = np.deg2rad(degrees*sign)
                c,s = np.cos(theta),np.sin(theta)
                source = (xy-pivot-z-t*distance*sign)@np.array([[c,-s],[s,c]])+pivot+z
                if name in ('bend','opposing_bend','local_bend'):
                    # Keep the connection fixed. A local bend after sample 10
                    # may also counter-rotate a rotating arm.
                    beta = np.deg2rad(sign*(3 if name=='bend' else -4))
                    u,v = np.cos(beta),np.sin(beta)
                    hinge = p[54][10]+z
                    turned = (source-hinge)@np.array([[u,-v],[v,u]])+hinge
                    w = np.clip(.5+((source-hinge)@axis)*.1,0.,1.)
                    source = source+(turned-source)*w[...,None]
                if name.startswith('local_'):
                    source = xy+taper*(source-xy)
                crop = gaussian_filter(_sample(raw,source).astype('f'),.7)
                fit = read(crop,z-center+43)
                pixel = match(crop,z-center+43)
                fit['pixel'] = pixel
                if pixel['valid'] and clean['pixel']['valid']:
                    fit['change'] = pixel['slide']-clean['pixel']['slide']
                if fit['usable']:
                    change = np.subtract(fit['normal'],clean['normal'])
                    fit.update(_fit(H,change))
                trials.append(fit)
            row['controls'][name] = trials

    valid = [t for t,row in rows.items() if row['clean']['usable']]
    results = {}
    for name,(distance,degrees) in tests.items():
        values = [sign*trial['slide'] for t in valid
                  for sign,trial in zip((-1,1),rows[t]['controls'][name]) if trial['usable']]
        pixels = [sign*trial['change'] for t in valid
                  for sign,trial in zip((-1,1),rows[t]['controls'][name])
                  if 'change' in trial]
        results[name] = dict(input=[distance,degrees],tested=len(valid)*2,usable=len(values),
                             bend_degrees={'bend':3,'opposing_bend':-4,'local_bend':-4}.get(name,0),
                             pixel_valid=len(pixels),
                             pixel_hits=sum(x>1 if distance else abs(x)>1 for x in pixels),
                             pixel_range=[min(pixels),max(pixels)] if pixels else [],
                             flagged=sum(abs(x)>1 for x in values),
                             correct_sign_over_one=sum(x>1 for x in values) if distance else None,
                             range=[min(values),max(values)] if values else [])
    complete = [t for t in valid if len(rows[t]['anchors'])==4]
    flips = []
    for t in complete:
        estimates = [c['slide'] for c in rows[t]['anchors'].values()]
        if min(estimates)<0<max(estimates):
            flips.append(t)
    all_anchors = []
    reversals = []
    for t,row in rows.items():
        values = [item['slide'] for item in row['pixels'].values() if item['valid']]
        if len(values)==4:
            all_anchors.append(t)
            if min(values)<0<max(values):
                reversals.append(t)
    return dict(H=H.tolist(),frames=valid,rows=rows,tests=results,complete=complete,
                flips=flips,pixel_complete=all_anchors,pixel_flips=reversals)
