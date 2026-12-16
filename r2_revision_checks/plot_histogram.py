"""Plot the full candidate distributions from the R1 Table D.3 stream."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
table = pd.read_csv(ROOT / 'histogram.csv')
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if f in fonts)
ink = '#111111'
mean_c, q10_c = '#0072B2', '#D55E00'
plt.rcParams.update({'font.family': font, 'font.size': 10.2, 'axes.labelsize': 10.8,
                     'text.color': ink, 'axes.labelcolor': ink, 'axes.edgecolor': ink,
                     'xtick.color': ink, 'ytick.color': ink, 'axes.linewidth': 1.05,
                     'axes.labelweight': 'bold', 'mathtext.fontset': 'stix', 'svg.fonttype': 'path'})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.35, 2.95), gridspec_kw={'width_ratios': [3.45, 1.2]})
fig.subplots_adjust(left=.10, right=.985, top=.82, bottom=.20, wspace=.30)
x = np.arange(5, 100, 10)
for i, (tag, name, fill, edge) in enumerate([
    ('mean_pct', 'Mean search', mean_c, '#004B7A'),
    ('q10_pct', r'Embedded $\mathbf{q}_{\mathbf{10}}$ search', q10_c, '#9A4200'),
]):
    v = table[tag].values
    a.bar(x + (i - .5) * 4.25, v[:10], width=4.08, label=name, color=fill, edgecolor=edge, linewidth=.4, zorder=3)
    b.bar(i, v[10], width=.72, color=fill, edgecolor=edge, linewidth=.4, zorder=3)
    b.text(i, v[10] + 1.3, f'{v[10]:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10.4)
for ax in (a, b):
    for side in ('top', 'right', 'bottom', 'left'):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.05)
        ax.spines[side].set_color(ink)
    ax.tick_params(direction='in', length=3.2, width=.9, pad=4)
    ax.grid(axis='y', color='#D0D0D0', lw=.55, zorder=0)
    ax.set_axisbelow(True)
a.set(xlim=(0, 100), ylim=(0, 14), xticks=np.arange(0, 101, 10), yticks=np.arange(0, 15, 2))
a.set_ylabel('Share of all draws (%)', labelpad=5)
a.set_xlabel(r'Equivalent initiation time, $t_{\mathrm{eq}}$ (years)', labelpad=5)
a.legend(loc='upper right', frameon=False, prop={'weight': 'bold', 'size': 9.2},
         handlelength=1.15, handletextpad=.4)
b.set(xlim=(-.65, 1.65), ylim=(0, 62), yticks=np.arange(0, 61, 10))
b.set_xticks([0, 1], ['Mean', r'$q_{10}$'])
b.set_xlabel('At 100 years', labelpad=5)
b.set_title('Share at the cap (%)', fontsize=11.0, fontweight='bold', pad=8)
a.text(0.03, 0.97, '(c)', transform=a.transAxes, fontsize=12.0, fontweight='bold', ha='left', va='top')

for suffix in ['svg', 'png']:
    fig.savefig(ROOT / f'R2_saturation.{suffix}', dpi=600, facecolor='white')
plt.close(fig)
