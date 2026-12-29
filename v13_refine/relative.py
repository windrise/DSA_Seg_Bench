"""Aperture-aware compatibility of two local translations in original cine frames.

A compatible pair is not an attachment. It only means that two independent
response surfaces admit a near-optimal common translation on a finite grid.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.signal import correlate


def coarse(reference, moving, center, radius, search=50):
    """Broad image-context translation only. No previously computed flow."""
    x, y = np.rint(center).astype(int)
    def patch(im, h):
        if min(x, y, im.shape[1]-1-x, im.shape[0]-1-y) < h+12:
            raise ValueError('Motion search leaves the image')
        a = im[y-h-12:y+h+13,x-h-12:x+h+13].astype('f')
        return (gaussian_filter(a,.7)-gaussian_filter(a,6.))[12:-12,12:-12]
    r = patch(reference,radius)
    r -= r.mean()
    z = patch(moving,radius+search)
    def corr(v,w):
        return correlate(v,w,mode='valid')
    ones = np.ones_like(r)
    denom = np.sum(r*r)*(corr(z*z,ones)-corr(z,ones)**2/r.size)
    f = corr(z,r)/np.sqrt(np.maximum(1e-4,denom))
    i,j = np.unravel_index(f.argmax(), f.shape)
    shift = np.array([j-search,i-search],float)
    if 0<i<2*search and 0<j<2*search:
        for k, v in enumerate((f[i,j-1:j+2], f[i-1:i+2,j])):
            lo, mid, hi = v
            if lo+hi < 2*mid:
                shift[k] += np.clip((lo-hi)/(2*(lo+hi-2*mid)), -.5, .5)
    return shift, float(f[i,j])


def sections(path, a, b, width, outer=False):
    """Reference-only scan positions. B27's far flank faces increasing y."""
    p = gaussian_filter1d(np.asarray(path,float),1.5,axis=0)
    g = np.gradient(gaussian_filter1d(p.astype('f'),1.7,axis=0,mode='nearest'),axis=0)
    n = g[:,::-1]*[1,-1]
    n /= np.maximum(.01,np.linalg.norm(n,axis=1,keepdims=True))
    n *= np.where(n[:,1:]<0,-1,1)
    if len(p)<b or np.any(np.linalg.norm(n[a:b],axis=1)<.99):
        raise ValueError('Invalid scan geometry')
    d = np.arange(0 if outer else -width,width+1)
    return p[a:b,None,:]+n[a:b,None,:]*d[None,:,None], n[a:b].mean(axis=0)


def unit(im, xy):
    if not (np.isfinite(xy).all() and (xy>=0).all() and (xy<=np.array(im.shape[::-1])-1).all()):
        raise ValueError('Scan outside image')
    v = map_coordinates(im,[xy[...,1],xy[...,0]],order=1,output=float)
    v -= v.mean(axis=-1,keepdims=True)
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.)


def mismatch(x,y,offset=0):
    """Minimum worst-arm NCC loss. An offset moves B54's score grid in y."""
    if x.shape!=y.shape or x.ndim!=2 or abs(offset)>=x.shape[0]:
        raise ValueError('Expected matching 2-D score grids with overlap')
    u, v = x.max()-x, y.max()-y
    if offset>0:
        u, v = u[offset:], v[:-offset]
    elif offset<0:
        u, v = u[:offset], v[-offset:]
    return float(np.maximum(u,v).min())


def direction_controls(x,y,n):
    """Translate a score surface by signed 2 px along/across B27, rounded to a grid cell."""
    n = n/np.linalg.norm(n)
    def overlap(i):
        return slice(max(0,i),min(len(x),len(x)+i))
    def shifted(vector):
        dx,dy = np.rint(4*vector).astype(int)
        l1 = x.max()-x[overlap(dy),overlap(dx)]
        l2 = y.max()-y[overlap(-dy),overlap(-dx)]
        return float(np.maximum(l1,l2).min())
    return {name:[shifted(v*d) for d in (-2,2)] for name,v in
            [('normal',n),('tangent',n[::-1]*[1,-1])]}


def relative(a,p,frames):
    scans = {'27': sections(p[27],25,50,10,True), '54':sections(p[54],3,13,4),
             '27up':sections(p[27],20,33,10,True), '27dn':sections(p[27],38,51,10,True),
             '134':sections(p[134],5,14,4)}
    ref = gaussian_filter(a[52].astype('f'),.7)
    target = {k:unit(ref,q) for k,(q,n) in scans.items()}
    grid = np.arange(-7.,7.01,.25)
    shifts = np.stack(np.meshgrid(grid,grid),-1)
    out = {}
    for t in frames:
        z, corr = coarse(a[52],a[t],p[54][0],28)
        zz, c2 = coarse(a[52],a[t],p[54][0],20)
        row = dict(init=z.tolist(),ncc=[corr,c2],delta=float(np.linalg.norm(z-zz)))
        out[t] = row
        if min(corr,c2)<.6 or row['delta']>2:
            row['reject']='coarse'
            continue
        im = gaussian_filter(a[t].astype('f'),.7)
        surface, span, peaks = {}, {}, {}
        for k,(q,n) in scans.items():
            v = unit(im,q+z+shifts[:,:,None,None,:])
            f = (v*target[k]).sum(-1).mean(-1)
            surface[k] = f
            near = shifts[f>=f.max()-.01]
            spans = np.ptp(near@np.stack((n,n[::-1]*[1,-1])).T/np.linalg.norm(n),axis=0)
            span[k] = spans.tolist()
            peak = shifts[np.unravel_index(f.argmax(),f.shape)]
            peaks[k]=[float(f.max()),*peak.tolist()]
        row.update(span=span,peaks=peaks)
        if any(peaks[k][0]<.9 or max(map(abs,peaks[k][1:]))>=7 for k in ('27','54')):
            row['reject']='weak_or_boundary'
            continue
        x,y = surface['27'],surface['54']
        row.update(loss=mismatch(x,y),axes=direction_controls(x,y,scans['27'][1]),
                   off_y={d:mismatch(x,y,4*d) for d in [-2,-1,1,2]},
                   within27=mismatch(surface['27up'],surface['27dn']),
                   alternate=mismatch(surface['134'],y))
        q = scans['54'][0]
        c = (unit(im,q+z+shifts[:,:,None,None,:])*target['54']).sum(-1)
        row['within54']=mismatch(c[...,:5].mean(-1),c[...,5:].mean(-1))
    return out
