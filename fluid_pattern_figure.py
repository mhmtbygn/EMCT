"""Four-panel figure of the speed-map pattern analysis.

Panel (a) shows one slice of inferred speed per mouse, drawn from the NIfTI
speed maps (the plane with the most valid voxels) or, when the maps are not at
hand, from a prepared image of those slices. Panels (b)-(d) are drawn from the
saved result tables of fluid.py and copula_validation.py.

Summary method, identical for figure and summary table: within each mouse the
leave-one-mouse-out ratios are averaged over the three planes, and the
horizontal bars are medians over mice.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec

from nifti_helpers import read_nii

SCALES = [1, 2, 4]
LABEL = {1: '100 µm', 2: '200 µm', 4: '400 µm'}
COLOUR = {1: '#4C72B0', 2: '#55A868', 4: '#C44E52'}
MARKER = {1: 'o', 2: 's', 4: '^'}


def style():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
        'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'legend.frameon': False,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
        'savefig.dpi': 600, 'savefig.facecolor': 'white'})


def summaries(results):
    mh = pd.read_csv(results / 'fluid_mouse_holdout.csv')
    ratio = (mh[mh.split == 'leave_mouse_out']
             .groupby(['mouse', 'step', 'order']).ratio.mean().reset_index())
    oi = pd.read_csv(results / 'fluid_order_increments.csv')
    gain = oi[oi.split == 'mouse_out'][['mouse', 'step', 'third_gain']].copy()
    gain['mbit'] = 1000 * gain.third_gain
    ca = pd.read_csv(results / 'copula_animal_scores.csv')
    cp = ca.pivot_table(index=['mouse', 'step'], columns='model', values='logloss').reset_index()
    cp['excess'] = cp.gaussian_copula - cp.pairwise_maxent
    return ratio, gain, cp


def slice_panel(ax, fig, data, image):
    if data is not None:
        maps = sorted(Path(data).glob('*.nii'))
        n = len(maps)
        rows = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=ax.get_subplotspec(),
                                                height_ratios=[0.14, 1], hspace=0)
        sub = gridspec.GridSpecFromSubplotSpec(1, n + 3, subplot_spec=rows[1],
                                               width_ratios=[1] * n + [0.1, 0.06, 0.3], wspace=0.05)
        box = ax.get_position()
        ax.remove()
        im = None
        for k, f in enumerate(maps):
            ar, _ = read_nii(f.read_bytes())
            z = int(np.argmax(np.isfinite(ar).sum((0, 1))))
            a = fig.add_subplot(sub[0, k])
            im = a.imshow(np.log10(np.maximum(ar[:, :, z].T, 1e-6)), origin='lower', cmap='viridis',
                          vmin=-3, vmax=1.5)
            a.text(0.5, -0.03, f.stem.split('_')[0], transform=a.transAxes, ha='center', va='top', fontsize=7.5)
            a.axis('off')
        cb = fig.colorbar(im, cax=fig.add_subplot(sub[0, n + 1]))
        cb.set_label('log$_{10}$ speed (µm/s)')
        fig.text(box.x0, box.y1, '(a) Inferred speed, one slice per mouse',
                 fontsize=plt.rcParams['axes.titlesize'], va='top')
    else:
        ax.imshow(plt.imread(image))
        ax.axis('off')
        ax.set_title('(a) Inferred speed, one slice per mouse')


def draw(results, out, data=None, image=None):
    style()
    ratio, gain, cp = summaries(results)
    fig = plt.figure(figsize=(5.7, 5.0))
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[0.62, 1], hspace=0.42, wspace=0.55,
                           left=0.09, right=0.985, top=0.95, bottom=0.1)
    slice_panel(fig.add_subplot(gs[0, :]), fig, data, image)
    rng = np.random.default_rng(4)

    ax = fig.add_subplot(gs[1, 0])
    for k, st in enumerate(SCALES):
        for o in [2, 3, 4]:
            v = ratio[(ratio.step == st) & (ratio.order == o)].ratio.values
            x = o + (k - 1) * 0.22
            ax.scatter(x + rng.uniform(-0.04, 0.04, len(v)), v, s=9, color=COLOUR[st],
                       marker=MARKER[st], alpha=0.85, lw=0)
            ax.plot([x - 0.09, x + 0.09], [np.median(v)] * 2, color='k', lw=1.2)
    ax.axhline(1, color='k', ls=':', lw=0.7)
    ax.set_xticks([2, 3, 4])
    ax.set_xticklabels(['Pairwise', 'Third', 'Fourth'])
    ax.set_xlabel('Max-ent order')
    ax.set_ylabel('All-high squares: obs / pred')
    ax.set_title('(b) Pairwise over-predicts on average')

    ax = fig.add_subplot(gs[1, 1])
    for k, st in enumerate(SCALES):
        v = gain[gain.step == st].mbit.values
        ax.scatter(k + rng.uniform(-0.1, 0.1, len(v)), v, s=11, color=COLOUR[st], marker=MARKER[st],
                   lw=0, label=LABEL[st])
        ax.plot([k - 0.2, k + 0.2], [np.median(v)] * 2, color='k', lw=1.2)
    ax.axhline(0, color='k', ls=':', lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['100', '200', '400'])
    ax.set_xlabel('Square side (µm)')
    ax.set_ylabel('Third-order gain (mbit/pattern)')
    ax.set_title('(c) Small, consistent gain')
    ax.set_ylim(-0.5, 13)
    ax.legend(loc='upper left', handlelength=1, borderaxespad=0.2)

    ax = fig.add_subplot(gs[1, 2])
    for k, st in enumerate(SCALES):
        v = cp[cp.step == st].excess.values
        ax.scatter(k + rng.uniform(-0.1, 0.1, len(v)), v, s=11, color=COLOUR[st], marker=MARKER[st], lw=0)
        ax.plot([k - 0.2, k + 0.2], [np.median(v)] * 2, color='k', lw=1.2)
    ax.axhline(0, color='k', ls=':', lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['100', '200', '400'])
    ax.set_xlabel('Square side (µm)')
    ax.set_ylabel('Copula − pairwise log-loss (bits)')
    ax.set_title('(d) Copula fits worse')
    ax.set_ylim(-0.01, 0.15)

    fig.savefig(out)
    plt.close(fig)
    pw = ratio[ratio.order == 2].pivot(index='mouse', columns='step', values='ratio')
    print('pairwise obs/pred, plane mean per mouse:\n', pw.round(4))
    print('median over mice:', pw.median().round(3).to_dict())
    print('third-order gain median (mbit):', gain.groupby('step').mbit.median().round(2).to_dict())
    print('copula excess median (bits):', cp.groupby('step').excess.median().round(3).to_dict())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True, help='folder with the saved result tables')
    p.add_argument('--out', type=Path, required=True, help='output image file')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--data', type=Path, help='folder with the NIfTI speed maps')
    g.add_argument('--slice-image', type=Path, help='prepared image of the slice panel')
    a = p.parse_args()
    draw(a.results, a.out, a.data, a.slice_image)


if __name__ == '__main__':
    main()
