from pathlib import Path
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, colors
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch
ROOT=Path(__file__).resolve().parent
from typing import Tuple
import json
LOW_QUANTILE = 0.001
HIGH_QUANTILE = 0.999
MAX_PCA_POINTS = 500_000
MAX_GRID_SIDE = 1_600
TARGET_POINTS_PER_CELL = 5.0


def pca_basis(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(points)
    if count > MAX_PCA_POINTS:
        indices = np.linspace(0, count - 1, MAX_PCA_POINTS, dtype=np.int64)
        sample = points[indices]
    else:
        sample = points

    center = np.median(sample, axis=0)
    centered = sample - center
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return center, eigenvectors[:, order], eigenvalues[order]


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


pts = np.load(ROOT / 'cabbage.npz')['xyz'].astype(float)
assert pts.shape == (503469, 3)
center,basis,_=pca_basis(pts)
projected=(pts-center)@basis
low, high=np.quantile(projected[:,:2],[LOW_QUANTILE,HIGH_QUANTILE],axis=0)
span=high-low
within=np.all((projected[:,:2]>=low)&(projected[:,:2]<=high),axis=1)
uv=projected[within,:2]
cell=max(np.sqrt(np.prod(span)*TARGET_POINTS_PER_CELL/len(uv)),span.max()/MAX_GRID_SIDE,1e-6)
shape=np.ceil(span/cell).astype(int)+1
ij=np.clip(((uv-low)/cell).astype(int),0,shape-1)
occupied=np.zeros((shape[1],shape[0]),dtype=bool)
occupied[ij[:,1],ij[:,0]]=True
occupied=ndimage.binary_closing(occupied,structure=np.ones((3,3),bool),iterations=2)
occupied=ndimage.binary_fill_holes(largest_component(occupied))
rr,cc=np.nonzero(occupied)
occupied=occupied[rr.min():rr.max()+1,cc.min():cc.max()+1]
width=occupied.shape[0]*cell/10
length=occupied.shape[1]*cell/10
area=occupied.sum()*(cell/10)**2
np.testing.assert_allclose([length,width,area],[11.30,5.19,29.60],atol=0.005,rtol=0)
output = ROOT / 'generated'
output.mkdir(exist_ok=True)
(output / 'measurements.json').write_text(json.dumps(dict(length_cm=length, width_cm=width, area_cm2=area),indent=2),encoding='utf8')
sample=projected[np.random.default_rng(7).choice(len(pts),63000,False)]
u,v,h=sample.T
oblique_x=u*.98-h*.20
oblique_y=v*.72+h*.69
fgcolor='#266352'
blue='#254f69'
for lang in ['en']:
    chinese=lang=='zh'
    font=FontProperties(family='DejaVu Sans')
    def label(a,b):return b if chinese else a
    mpl = {'font.size':9,'savefig.facecolor':'white'}
    with plt.rc_context(mpl):
        fig=plt.figure(figsize=(7.0,2.95),layout='constrained')
        gs=fig.add_gridspec(1,2,width_ratios=[.98,1.04],wspace=.05)
        left=fig.add_subplot(gs[0]);right=fig.add_subplot(gs[1])
        order=np.argsort(h)
        left.scatter(oblique_x[order],oblique_y[order],c=h[order],cmap='viridis',s=.2,linewidths=0,alpha=.90,rasterized=True,vmin=np.quantile(h,.02),vmax=np.quantile(h,.98))
        left.set_title(label('A   Segmented leaf point cloud','A   手动分割的单叶点云'),fontproperties=font,fontsize=11,loc='left',pad=11)
        left.text(.02,-.015,label('Oblique view · color indicates distance from the PCA plane','斜视图 · 颜色表示相对 PCA 平面的有向距离'),transform=left.transAxes,fontproperties=font,fontsize=7,color='#3b4447')
        left.set_aspect('equal',adjustable='datalim');left.axis('off');left.margins(.05,.14)
        right.set_title(label('B   Footprint on the PCA plane','B   PCA 平面上的投影区域'),fontproperties=font,fontsize=11,loc='left',pad=11)
        rgba=np.zeros((*occupied.shape,4));rgba[occupied]=colors.to_rgba(fgcolor)
        right.imshow(rgba,extent=(0,length,0,width),origin='lower',interpolation='nearest')
        right.plot([0,0,length,length],[-.25,0,0,-.25],c='#78858a',lw=.6,alpha=.55,ls=':')
        right.plot([-.25,0,0,-.25],[0,0,width,width],c='#78858a',lw=.6,alpha=.55,ls=':')
        xmeasure=length+0.55
        right.add_patch(FancyArrowPatch((0,-.55),(length,-.55),color=blue,arrowstyle='<->',mutation_scale=9,lw=.9))
        right.add_patch(FancyArrowPatch((xmeasure,0),(xmeasure,width),color=blue,arrowstyle='<->',mutation_scale=9,lw=.9))
        right.text(length/2,-1.05,label(f'Length {length:.2f} cm',f'叶长 {length:.2f} cm'),ha='center',va='center',fontproperties=font,fontsize=9,color=blue)
        right.text(xmeasure+.54,width/2,label(f'Width {width:.2f} cm',f'叶宽 {width:.2f} cm'),rotation=90,ha='center',va='center',fontproperties=font,fontsize=8,color=blue)
        right.text(length/2,width+1.18,label(f'Projected area {area:.2f} cm²',f'单面投影面积 {area:.2f} cm²'),ha='center',fontproperties=font,fontsize=9,color=fgcolor)
        right.set(xlim=(-.65,length+1.9),ylim=(-1.65,width+1.8),aspect='equal')
        right.axis('off')
        fig.savefig(output/f'R2-5_leaf_measurement_{lang}.png',dpi=275,bbox_inches='tight',pad_inches=.08)
        plt.close(fig)
print('Measurements',length,width,area,len(pts),cell,occupied.sum())
