"""Minimize pixel error over every bilinear cell of the synthetic EHT library."""
import numpy as np
from numpy.polynomial import Polynomial
from .observed_sources import D,SOURCES,load_dataset,write


def best_fit(images,targets,obs):
    # A cell is p(v) + u q(v). Interior minima obey u = -p.q/q.q
    # after subtracting the observed image. Also test all four edges.
    best=(np.inf,None)
    for row,col in np.ndindex(24,24):
        block=images[row:row+2,col:col+2]
        a=block[0,0]-obs
        b=block[1,0]-block[0,0]
        c=block[0,1]-block[0,0]
        d=block[1,1]-block[1,0]-c
        dot=lambda x,y: np.dot(x.ravel(),y.ravel())
        A=Polynomial([dot(a,a),2*dot(a,c),dot(c,c)])
        B=Polynomial([dot(a,b),dot(a,d)+dot(b,c),dot(c,d)])
        C=Polynomial([dot(b,b),2*dot(b,d),dot(d,d)])
        derivative=A.deriv()*C*C-2*B*B.deriv()*C+B*B*C.deriv()
        roots=derivative.roots()
        vs=[0.,1.,*(z.real for z in roots if abs(z.imag)<1e-8 and 0<z.real<1)]
        uv=[(np.clip(-B(v)/C(v),0,1),v) for v in vs if C(v)>0]
        for u in (0.,1.):
            edge=c+u*d
            v=np.clip(-dot(a+u*b,edge)/max(dot(edge,edge),1e-30),0,1)
            uv.append((u,v))
        for u,v in uv:
            value=np.linalg.norm(a+u*b+v*c+u*v*d)/np.linalg.norm(obs)
            if value<best[0]:
                label=targets[row,col]+u*(targets[row+1,col]-targets[row,col])+v*(targets[row,col+1]-targets[row,col])
                best=value,label
    return best


if __name__=="__main__":
    ds=load_dataset(D/"dataset.zip")
    rows=[]
    for source in SOURCES:
        obs=np.load(D/(source+".npz"))["image"].astype(float)
        err,(a,i)=best_fit(ds.images["eht"].astype(float).reshape(25,25,64,64),ds.targets.reshape(25,25,2),obs)
        rows.append(dict(source=source,spin=a,inclination_deg=i,relative_image_error=err))
    write("best_interpolated_fit.csv",rows)
    print(rows)
