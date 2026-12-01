"""Compare the observed images with the best grid images at four exact rotations."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from .observed_sources import D, OUT, SOURCES, load_dataset, write

def main():
    dataset=load_dataset(D/"dataset.zip")
    sims=dataset.images["eht"]
    obs=np.stack([np.load(D/(name+".npz"))["image"] for name in SOURCES])
    fig,axes=plt.subplots(2,4,figsize=(10,5.6),layout="constrained")
    rows=[]
    for j,(name,image) in enumerate(zip(("M87*","Sgr A*"),obs)):
        fits=[]
        for k in range(4):
            distances=cdist(np.rot90(image,-k).reshape(1,-1),sims.reshape(len(sims),-1))[0]
            idx=distances.argmin()
            err=distances[idx]/np.linalg.norm(image)
            fits.append((err,k,idx))
            rows.append(dict(source=name,rotation_deg=90*k,simulation_id=idx,spin=dataset.targets[idx,0],
                             inclination_deg=dataset.targets[idx,1],relative_image_error=err))
        best,k,idx=min(fits)
        fixed=sims[fits[0][2]]
        aligned=np.rot90(sims[idx],k)
        vmax=max(image.max(),fixed.max(),aligned.max())
        for col,(label,panel) in enumerate([("Observed",image),("Best fixed grid image",fixed),
                                            (f"Best of four rotations ({90*k}°)",aligned),("Observed minus rotated fit",image-aligned)]):
            ax=axes[j,col]
            if col==3:
                v=abs(panel).max()
                ax.imshow(panel,cmap="RdBu_r",vmin=-v,vmax=v,origin="lower")
            else:
                ax.imshow(panel,cmap="inferno",vmin=0,vmax=vmax,origin="lower")
            if col==0:
                ax.set_ylabel(name,fontsize=13)
            if col in (1,2):
                ax.set_xlabel(f"Relative error {(fits[0][0] if col==1 else best):.3f}")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(label,fontsize=10)
    write("orientation.csv",rows)
    fig.savefig(OUT/"image_comparison.png",dpi=180)
    print(rows)
if __name__=="__main__":
    main()
