"""B54 opposite-side exit probes. Profile-level simulations keep motion fixed."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from search import move, normal, sample, need


def _rays(ref, trunk, anchor):
    """Find outward crossings of the projected far wall, in reference pixels."""
    u = gaussian_filter1d(trunk.astype(float), 2., axis=0)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(u, axis=0), axis=1))]
    need(np.all(np.diff(s)>0), 'Degenerate trunk')
    n = normal(u)
    tree = cKDTree(u)
    j = tree.query(anchor)[1]
    if np.dot(n[j], anchor-u[j]) < 0:
        n *= -1
    off = np.arange(0., 16.01, .25)
    prof = sample(gaussian_filter(ref.astype('f'), .7),
                  u[:,None,:]-off[:,None]*n[:,None,:])
    rise = gaussian_filter1d(prof, .9/.25, axis=1, order=1)/.25
    band = (off>2)&(off<10)
    peak = rise[:,band].argmax(1)
    valid = (peak>0)&(peak<band.sum()-1)&(rise[:,band].max(1)>0)
    radius = gaussian_filter1d(off[band][peak], 2.)
    angles = np.arange(-20,51)
    r = np.deg2rad(angles)
    directions = np.stack([-np.cos(r), np.sin(r)], axis=1)
    distances = np.arange(1.,65.,.1)
    line = anchor + distances[:,None]*directions[:,None,:]
    k = tree.query(line)[1]
    rel = line-u[k]
    ss = s[k]+(rel*n[k][...,::-1]*[-1,1]).sum(-1)
    signed = (rel*n[k]).sum(-1)
    beyond = -signed-np.interp(ss,s,radius)
    at = np.argmax(beyond>0, axis=1)
    ix = np.arange(len(at)),at
    # Reject tangencies, endpoint extrapolation and missing/edge gradient peaks.
    outward = (directions*n[k[ix]]).sum(1)<0
    crossed = (at>0)&(signed[:,0]>0)&(beyond[ix]>0)&outward
    keep = crossed & (ss[ix]>5)&(ss[ix]<s[-1]-4)&valid[k[ix]]
    return angles[keep], line[ix][keep], directions[keep], distances[at[keep]]


def _response(g):
    """One shared lateral offset for both blocks in each frame."""
    def k(i):
        return (4*(g[...,i-2]+g[...,i+2])-g[...,i-4]-g[...,i+4]-6*g[...,i])/6
    return np.minimum(np.minimum(g[...,2],g[...,10])-g[...,6],
                      k(6)-np.maximum(0,np.maximum(k(4),k(8))))


def _qualified(hit):
    return hit[0] & (hit[1:5].sum(0)>=3) & (hit[5:].sum(0)>=3)


def exit_fan(a, get, p, near, early):
    """Return JSON-friendly probe evidence. Angles increase from left toward down."""
    times = [52]+list(map(int,near))+list(map(int,early))
    need(len(near)==len(early)==4 and len(set(times))==9, 'Need two disjoint four-frame sets')
    theta, origin, direction, distance = _rays(a[52],p[27],p[54][0])
    q = origin[:,None,:]+direction[:,None,:]*np.arange(1,7)[:,None]
    n = direction[:,::-1]*[-1.,1.]
    grid = np.arange(-8.,8.01,.5)
    profiles, masks = [], []
    for t in times:
        z, good = move(q,t,get)
        xy = z[...,None,:]+grid[:,None]*n[:,None,None,:]
        observed = sample(gaussian_filter(a[t].astype('f'),.7),xy)
        profiles.append(observed.reshape(len(theta),2,3,len(grid)).mean(2))
        masks.append(good.all(-1))
    profiles = np.asarray(profiles)
    masks = np.asarray(masks)
    eligible = _qualified(masks)
    horizontal = abs(theta)<=15

    def detect(amplitude, offset):
        # Optimistic sensitivity diagnostic only. Modify sampled profiles, never images
        # or trajectories. This is not independent vessel detection or an ROC estimate.
        g = profiles-amplitude*np.exp(-.5*((grid-offset)/1.7)**2)
        hits = np.stack([(_response(g[...,j:j+25:2])>0).all(-1) for j in range(9)])
        return hits.any(0)&masks

    real = detect(0,0)
    passed = _qualified(real)
    def totals(x):
        return dict(all=int(x.sum()), horizontal=int((x&horizontal).sum()))

    simulations = []
    for amp in (30,15):
        for shift in (-1,0,1):
            sim = _qualified(detect(amp,shift))
            simulations.append(dict(amplitude=amp,offset=shift,detected=totals(sim),
                                    angles=theta[sim].tolist()))
    rays = []
    for i,angle in enumerate(theta):
        label = 'supported' if passed[i] else ('not_detected' if eligible[i] else 'insufficient')
        rays.append(dict(angle=int(angle), origin=origin[i].tolist(), end=q[i,-1].tolist(),
                         distance=float(distance[i]), state=label,
                         valid=[t for j,t in enumerate(times) if masks[j,i]],
                         hits=[t for j,t in enumerate(times) if real[j,i]]))
    return dict(times=times, rays=rays, tested=totals(np.ones(len(theta),bool)),
                eligible=totals(eligible), detected=totals(passed),
                eligible_angles=theta[eligible].tolist(), simulations=simulations,
                rule=dict(angle_deg=[-20,50,1],horizontal_deg=15,blocks=[[1,3],[4,6]],
                          half_width=4,shift_px=[-2,2,.5],require_reference=True,
                          min_per_window=3,window_size=4,profile_only=True,sigma_px=1.7))


def refit(a,p,motion,near,early):
    """Secondary check where optical flow often drops out.

    Work on the original frames, with two independently fitted translations.
    Re-find the far wall in each image. Exclude the reference from replication.
    A shear, a bend or deformation beyond this local model can still be missed.
    """
    groups = [[t for t in group if 'reject' not in motion[t]] for group in (near,early)]
    if min(map(len,groups))<2:
        return dict(groups=groups, unavailable=True)
    angles,_,_,_ = _rays(a[52],p[27],p[54][0])
    target = angles[abs(angles)<=15]
    along = p[27][44]-p[27][25]
    along = along/np.linalg.norm(along)
    grid = np.arange(-8.,8.01,.5)
    def inspect(t,drift):
        row = motion[t]
        def shift(key):
            return np.array(row['init'])+row['peaks'][key][1:]
        trunk = p[27]+shift('27')+along*drift
        arm = p[54]+shift('54')
        theta,wall,direction,_ = _rays(a[t],trunk,arm[0])
        im = gaussian_filter(a[t].astype('f'),.7)
        # Empirical B54 contrast. Subtract an affine background through +/-4px
        # and taper to zero outside those flanks. No editing of the raw cine.
        strip = arm[3:9,None,:]+normal(p[54])[3:9,None,:]*grid[:,None]
        stripe = sample(im,strip).mean(0)
        contrast = np.maximum(0,np.interp(grid,[-4,4],stripe[[8,24]])-stripe)
        contrast[abs(grid)>=4] = 0
        idx = np.isin(theta,target)
        theta = theta[idx]
        d = direction[idx]
        q = wall[idx,None,:]+d[:,None,:]*np.arange(1,7)[:,None]
        n = d[:,::-1]*[-1.,1.]
        xy = q[...,None,:]+grid[:,None]*n[:,None,None,:]
        values = sample(im,xy).reshape(len(theta),2,3,len(grid)).mean(2)
        controls = dict(raw=0,half=.5*contrast,full=contrast,
                        high=30*np.exp(-.5*(grid/1.7)**2))
        outcomes = {}
        for tag,c in controls.items():
            h = values-c
            scores = np.stack([_response(h[...,j:j+25:2]).min(-1) for j in range(9)])
            outcomes[tag] = theta[scores.max(0)>0].tolist()
        return dict(valid=theta.tolist(),hits=outcomes,amplitude=float(contrast[16]),
                    arm=arm[0].tolist(),wall=wall[idx].tolist())
    tests = {}
    for drift in (0,-3,3):
        rows = {t:inspect(t,drift) for g in groups for t in g}
        def accepted(key):
            def votes(t):
                return rows[t]['valid'] if key=='valid' else rows[t]['hits'][key]
            keep = [sum(np.isin(target,votes(t)) for t in group)*3 >= 2*len(group)
                    for group in groups]
            return target[keep[0]&keep[1]].tolist()
        tests[drift] = dict(rows=rows,**{k:accepted(k) for k in ('valid','raw','half','full','high')})
    return dict(groups=groups,unavailable=False,target=target.tolist(),tests=tests)
