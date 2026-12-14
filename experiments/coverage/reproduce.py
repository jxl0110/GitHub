"""Recompute all distance records from the original ordered XYZ coordinates."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent


def compute(key):
    g = json.loads((ROOT / f"{key}_geometry.json").read_text(encoding="utf8"))
    T = np.asarray(g["center_to_scan_transform"])
    origin = np.asarray(g["scan_origin"])
    basis = np.asarray(g["scan_basis"])

    def crop(x):
        aligned = (x - origin) @ basis
        return aligned[aligned[:, 2] > g["roi_floor_mm"]]

    with np.load(ROOT / f"{key}.npz") as data:
        q = crop(data["q"].astype(float))
        x = {}
        for m in "MD":
            xyz = data[m].astype(float)
            assert len(xyz) == g["original_saved_centers"][m]
            x[m] = crop(xyz @ T[:3, :3].T + T[:3, 3])
    assert len(q) == g["reference_points"]
    tree = cKDTree(q)
    matched = min(map(len, x.values()))
    maps = {"q": q.astype("f4")}
    for row in g["table"]:
        method, regime = row["method"], row["regime"]
        points = x[method]
        n = {"original": len(points), "matched": matched, "budget25k": 25000}[regime]
        seeds = [None] if n == len(points) else [0, 1, 2]
        assert row["n"] == n and row["trials"] == len(seeds)
        distances = np.zeros(len(q))
        scores = []
        for seed in seeds:
            sample = points if seed is None else points[
                np.random.default_rng(seed).choice(len(points), n, replace=False)]
            d = cKDTree(sample).query(q, workers=4)[0]
            distances += d
            a = tree.query(sample, workers=4)[0].mean()
            b = d.mean()
            scores.append([a, b, (a+b)/2])
            record, = [r for r in g["seed_level"] if r["method"] == method
                       and r["regime"] == regime and r["seed"] == seed]
            check(scores[-1], record)
        check(np.mean(scores, axis=0), row)
        if regime == "matched":
            maps[method] = (distances / len(seeds)).astype("f4")
            print(key, method, n, "mean coverage (mm)", row["coverage"])
    return maps


def check(values, record):
    expected = [record[k] for k in ("accuracy", "coverage", "cd")]
    np.testing.assert_allclose(values, expected, atol=1e-7, rtol=0)


H = ROOT
OUT = ROOT / 'generated'
OUT.mkdir(exist_ok=True)
DATA = (
    ('Broccoli 5', H, 'XLH', 1, (-78, 34, 89, 140),
     'Projected leaf overlap', 6, 25, 20),
    ('Rice 5', H, 'SD', 1, (102, 245, 182, 338),
     'Outer narrow leaves', 40, 100, 25),
)
CONDS = [('M','original'), ('M','matched'), ('D','original')]
COLORS = ['#657085', '#457fa3', '#247362']
LABELS = ['2DGS+Mask, native', '2DGS+Mask, downsampled', 'VA-2DGS, native']
DARK = '#1d2835'


def read(d, key):
    a = json.loads((d/f'{key}_geometry.json').read_text(encoding='utf-8'))
    rows = {(r['method'],r['regime']):r for r in a['table']}
    rec = [rows[k] for k in CONDS]
    assert rec[1]['trials'] == 3 and rec[1]['n'] == rec[2]['n']
    assert rec[2]['n'] < rec[0]['n']

    assert all(abs(r['cd']-(r['coverage']+r['accuracy'])/2)<1e-9 for r in rec)
    return a, rec


def maps(cool_warm=False):
    fig = plt.figure(figsize=(8.55,5.08))
    gs = fig.add_gridspec(3,4,left=.032,right=.981,bottom=.068,top=.795,
                          height_ratios=[1.35,1,.13],hspace=.15,wspace=.13)
    fig.text(.018,.966,'B',size=15,weight='bold',va='top')
    fig.text(.071,.966,'Coverage at the same point count',size=13,weight='bold',va='top')
    rng = np.random.default_rng(24)
    statistics = {}
    cmap = (LinearSegmentedColormap.from_list('muted_blue_red', [
        '#244f80', '#547ead', '#8aabc8', '#cbc8bb', '#d8a087', '#bf6b56', '#933d3e',
    ]) if cool_warm else 'cividis')
    for group,(crop,d,k,axis,box,roi,cap,full_bar,roi_bar) in enumerate(DATA):
        g,rec = read(d,k)
        dat = compute(k)
        q,m,v = [dat[x] for x in ['q','M','D']]
        assert len(q)==len(m)==len(v)==g['reference_points']
        assert all(np.isfinite(a).all() for a in (q,m,v))
        assert abs(np.mean(m,dtype='f8')-rec[1]['coverage'])<1e-7
        assert abs(np.mean(v,dtype='f8')-rec[2]['coverage'])<1e-7
        x,z = q[:,axis],q[:,2]
        xd,zd = np.ptp(x)*.044,np.ptp(z)*.07
        bounds = (x.min()-xd,x.max()+xd,z.min()-zd,z.max()+zd)
        fig.text(.255+group*.482,.881,f'{crop} ({rec[2]["n"]:,} centers per method)',
                 ha='center',va='center',size=11,weight='bold')
        for j,method in enumerate(('2DGS+Mask','VA-2DGS')):
            fig.text(.143+(2*group+j)*.245,.816,method,ha='center',va='center',
                     size=9.2,weight='bold',color=DARK if cool_warm else COLORS[j+1])
        norm = Normalize(0,cap)
        cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),
                          cax=fig.add_subplot(gs[2,2*group:2*group+2]),
                          orientation='horizontal',ticks=np.linspace(0,cap,5),extend='max')
        cb.ax.tick_params(length=2,labelsize=7.5)
        cb.outline.set_linewidth(.5)
        cb.set_label('Reference-to-reconstruction distance (mm)',size=7.8,labelpad=2)
        rstat = {}
        for i,bb in enumerate((bounds,box)):
            mask = (x >= bb[0]) & (x <= bb[1]) & (z >= bb[2]) & (z <= bb[3])
            ids = np.flatnonzero(mask)
            vals = [float(np.mean(y[ids],dtype='f8')) for y in (m,v)]
            rstat['whole' if i==0 else 'local'] = dict(reference_points=len(ids),means_mm=vals)
            pts = rng.permutation(ids)[:125000]
            for j,(arr,method) in enumerate(zip((m,v), ('2DGS+Mask','VA-2DGS'))):
                ax = fig.add_subplot(gs[i,2*group+j])
                ax.scatter(x[pts],z[pts],s=.26 if i==0 else .46,c=arr[pts],
                           norm=norm,cmap=cmap,lw=0,rasterized=True)
                ax.set(xlim=bb[:2],ylim=bb[2:],aspect='equal',xticks=[],yticks=[])
                for spine in ax.spines.values(): spine.set_visible(False)
                if not j:
                    bx = bb[0]+(bb[1]-bb[0])*.035
                    bz = bb[2]+(bb[3]-bb[2])*.065
                    bl = [full_bar,roi_bar][i]
                    ax.plot([bx,bx+bl],[bz,bz],color=DARK,lw=1.25,solid_capstyle='butt')
                    ax.text(bx+bl/2,bz+(bb[3]-bb[2])*.022,f'{bl} mm',ha='center',size=6.9,
                            bbox=dict(fc='white',ec='none',alpha=.84,pad=.3))
                if i==0:
                    rect = Rectangle((box[0],box[2]),box[1]-box[0],box[3]-box[2],
                                     fill=False,lw=.85,ec=DARK if cool_warm else '#ab3c43',
                                     linestyle=(0,(3,2)) if cool_warm else '-')
                    if cool_warm:
                        rect.set_path_effects([patheffects.withStroke(linewidth=1.6,foreground='white')])
                    ax.add_patch(rect)
                else:
                    ax.set_title(roi if not j else 'Same reference region',size=8,pad=2)
                ax.text(.99,.04,f'{vals[j]:.2f} mm',transform=ax.transAxes,ha='right',va='bottom',
                        size=8.5,weight='bold',bbox=dict(fc='white',ec='none',alpha=.90,pad=.65))
        statistics[crop] = dict(display_color_cap_mm=cap, projection_axis=axis, box_mm=box, **rstat)
    for ext in ['png']:
        stem = 'R2-4B_coverage_blue-red' if cool_warm else 'R2-4B_coverage'
        fig.savefig(OUT/f'{stem}.{ext}',dpi=330,facecolor='white')
    stats_path = H/'broccoli_rice_coverage_plot_stats.json'
    expected = json.loads(stats_path.read_text(encoding='utf-8'))
    for name, result in statistics.items():
        for region in ('whole', 'local'):
            ref = expected[name][region]
            assert result[region]['reference_points'] == ref['reference_points']
            np.testing.assert_allclose(result[region]['means_mm'], ref['means_mm'], atol=1e-6, rtol=0)
    print('Whole and local coverage verified')
    plt.close(fig)


if __name__ == '__main__':
    import sys
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib import patheffects
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle
    matplotlib.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset':'stix',
                                'axes.spines.top': False, 'axes.spines.right': False,
                                'svg.fonttype':'none', 'pdf.fonttype':42, 'text.color':DARK})
    maps(True)
