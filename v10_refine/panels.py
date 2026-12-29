"""Aligned grayscale crops. Invalid portions remain transparent in the viewer."""
import base64
import io
import warnings
import numpy as np
from PIL import Image


def panels(a, get, arm, windows):
    from crosscheck import warp
    from track import interp
    x,y = np.rint(arm[-1]).astype(int)
    y0,x0 = y-23,x-25
    box = [x0-.5,y0-.5,50,40]
    yy,xx = np.mgrid[y0:y0+40,x0:x0+50]
    q = np.column_stack((xx.ravel(),yy.ravel())).astype('f')
    def layer(ts):
        frames=[]
        for t in ts:
            if t==52:
                z,valid=q,np.ones(len(q),bool)
            else:
                z,valid=warp(q,get,t)
            val=interp(a[t].astype('f'),z)
            val[~valid]=np.nan
            frames.append(val)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            center=np.nanmedian(frames,axis=0)
        enough=np.isfinite(frames).sum(axis=0)*2>=len(frames)
        rgba=np.stack([np.nan_to_num(center).round(),255*enough],axis=-1)
        buf=io.BytesIO()
        Image.fromarray(rgba.astype('uint8').reshape(40,50,2)).save(buf,'PNG')
        return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
    result=dict(box=box,ref=layer([52]))
    for name,w in windows.items():
        if w['frames']:
            result[name]=layer(w['frames'])
    return result
