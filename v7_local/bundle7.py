from checks7 import *
import base64,io,hashlib

def payload(a,p,obs,d,report,get):
    paths=obs[1]
    xy=np.vstack([p[k] for k in sorted(p)]).astype('f')
    frames={}
    for t in sorted(NEAR+OTHER+[52]):
        buf=io.BytesIO();Image.fromarray(a[t]).save(buf,'PNG')
        base='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
        tracks_t={}
        if t!=52:
            y,e,e2,diff=tracks(xy,get,t,pivot(t))
            good=(e<2.5)&(e2<3)&(diff<3)&((y>=1)&(y<511)).all(axis=1)
            j=0
            for k in sorted(p):
                n=len(p[k])
                if k in (1,2,3,15,27,36,44,53,54,59,62,69,70,80,85,92,93,94,98,116,133,134,141,166,201):
                    tracks_t[k]=[z.tolist() if ok else None for z,ok in zip(np.rint(y[j:j+n]*10).astype(int),good[j:j+n])]
                j+=n
        frames[t]=dict(img=base,motion=tracks_t)
    return dict(old={k:v.tolist() for k,v in p.items()},new={k:v.tolist() for k,v in paths.items()},
        frames=frames,metrics=d,audit=report)

def render(stage,data):
    from project_config import require_field
    data=dict(data,views={k:v for k,v in require_field('views').items() if k.startswith('v7_')})
    template=Path(__file__).with_name('compare.html.in').read_text()
    need(template.count('__V7DATA__')==1,'missing placeholder')
    text=template.replace('__V7DATA__',dump(data))
    (stage/'DSA_V7_分支对照.html').write_text(text)
    print('Verified dataset',hashlib.sha256(dump(data['new']).encode()).hexdigest(),len(text))
