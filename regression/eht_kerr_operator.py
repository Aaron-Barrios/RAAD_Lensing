"""Kerr equatorial-emission observables for a continuous physics-informed likelihood.

Integrates inverse radius and cos(theta) in scaled Mino time. See
Emission_and_Raytracing.tex. Only the fixed forward operator is tabulated here.
No archive images, split IDs, labels, or learned parameters enter the table.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter, map_coordinates
import torch
from torch.cuda.jiterator import _create_jit_fn

from .eht_rival_score import RESULTS

RAY = """
template <typename T>
T kerr_emission(T a, T inc, T x, T y, T isco) {
    T sn=sin(inc), cs=cos(inc), l=-x*sn;
    T eta=y*y+(x*x-a*a)*cs*cs;
    if (eta<=0) return 0;
    T b=sqrt(x*x+y*y+1), ib=1/b, ib2=ib*ib;
    T A=(a*a-eta-l*l)*ib2, B=3*(eta+(l-a)*(l-a))*ib2*ib;
    T C=-2*a*a*eta*ib2*ib2, D=-2*a*a*ib2;
    T horizon=1+sqrt(1-a*a), mu=2-horizon;
    T root=sqrt(isco), lm=(isco*isco-2*a*root+a*a)/(isco*root-2*root+a);
    T em=sqrt(1-2/(3*isco));
    T h=0.025, hh=h*h;
    T w=b/100000, u=cs, dw=1, du=y*sn*ib;
    T wold=w-h*dw+0.5*hh*w*(A+w*(B+C*w));
    T uold=u-h*du+0.5*hh*u*(A+D*u*u);
    T flux=0;
    int order=0;
    for(int k=0;k<405;k++) {
        T wn=2*w-wold+hh*w*(A+w*(B+C*w));
        T un=2*u-uold+hh*u*(A+D*u*u);
        if ((u>0)!=(un>0)) {
            T f=u/(u-un), wi=w+f*(wn-w);
            if (wi>0 && wi<b/horizon) {
                T r=b/wi, r32=r*sqrt(r), delta=r*r-2*r+a*a, g;
                if (r>=isco) {
                    g=sqrt(fmax((T)0,r*r*r-3*r*r+2*a*r32))/(r32+a-l);
                } else {
                    T H=(2*r-a*lm)/delta;
                    T ut=em*(1+2*(1+H)/r), up=em*(lm+a*H)/(r*r);
                    T tmp=isco/r-1, ur=-sqrt(2/(3*isco))*tmp*sqrt(tmp);
                    T t=r*r+a*a-a*l;
                    T pot=t*t-delta*(eta+(l-a)*(l-a));
                    T pr=(wn>=w ? 1 : -1)*sqrt(fmax((T)0,pot))/delta;
                    g=1/(ut-l*up-ur*pr);
                }
                T arg=asinh(2*(r-mu))-1.5;
                T J=exp(-0.5*arg*arg)/sqrt((r-mu)*(r-mu)+0.25);
                if (g>0 && g<5) flux+=(order==0 ? 1 : 1.5)*g*g*g*J;
            }
            order++;
            if(order==3) break;
        }
        if(wn<=0 || wn>=b/horizon) break;
        wold=w; w=wn; uold=u; u=un;
    }
    return flux;
}
"""


def quadrature(path, nside=200, nspin=47, ninc=57):
    kernel=_create_jit_fn(RAY)
    spin_angle=np.linspace(.018,np.pi/2-.001,nspin)
    inclination=np.linspace(.0005,np.pi/2-.0005,ninc)
    angles,tilts=np.meshgrid(spin_angle,inclination,indexing="ij")
    a=np.cos(angles.ravel())
    inc=tilts.ravel()
    z1=1+np.cbrt(1-a*a)*(np.cbrt(1+a)+np.cbrt(1-a))
    z2=np.sqrt(3*a*a+z1*z1)
    isco=3+z2-np.sqrt((3-z1)*(3+z1+2*z2))
    angular_width=40*800/799
    axis=((np.arange(nside)+.5)/nside-.5)*angular_width
    x,y=np.meshgrid(axis,axis)
    def gpu(v):
        return torch.as_tensor(v,dtype=torch.float32,device="cuda")
    x,y=gpu(x),gpu(y)
    target=(np.arange(64)+.5)*nside/64-.5
    yy,xx=np.meshgrid(target,target,indexing="ij")
    result=[]
    start=perf_counter()
    for j in range(0,len(a),12):
        args=[gpu(v[j:j+12,None,None]) for v in (a,inc,isco)]
        vals=kernel(args[0],args[1],x,y,args[2]).cpu().numpy()
        blur=gaussian_filter(vals,(0,.5*nside/64,.5*nside/64),mode="constant")
        obs=np.array([map_coordinates(im,[yy,xx],order=1) for im in blur])
        obs/=obs.sum((1,2),keepdims=True)
        result.append(dctn(obs,axes=(1,2),norm="ortho")[:,:24,:24].copy())
        if j%480==0:
            print(j,len(a),round(perf_counter()-start,1),flush=True)
    path.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path,spin_angle=spin_angle,inclination=inclination,
            coefficients=np.concatenate(result).reshape(nspin,ninc,24,24),nside=nside)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=RESULTS/"eht-kerr"/"operator.npz")
    parser.add_argument("--nside",type=int,default=200)
    parser.add_argument("--nspin",type=int,default=47)
    parser.add_argument("--ninc",type=int,default=57)
    args=parser.parse_args()
    quadrature(args.out,args.nside,args.nspin,args.ninc)
