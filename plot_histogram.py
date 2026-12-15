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
font = next(f for f in ('Times New Roman','Liberation Serif','DejaVu Serif') if f in fonts)
ink='#152839'
plt.rcParams.update({'font.family':font, 'font.size':10.5, 'axes.labelsize':11.5,
                     'text.color':ink, 'axes.labelcolor':ink, 'axes.edgecolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.linewidth':.65,
                     'axes.labelweight':'bold', 'mathtext.fontset':'stix', 'svg.fonttype':'path'})
fig,(a,b) = plt.subplots(1,2,figsize=(7.10,2.78),gridspec_kw={'width_ratios':[3.45,1.18]})
fig.subplots_adjust(left=.085,right=.987,top=.838,bottom=.207,wspace=.265)
navy,orange = '#0B3D75','#D35400'
x = np.arange(5,100,10)
for i,(tag,name,fill,edge) in enumerate([('mean_pct','Mean search',navy,navy),
                                       ('q10_pct',r'Embedded $\mathbf{q}_{\mathbf{10}}$ search',orange,'#A04000')]):
    v = table[tag].values
    a.bar(x + (i-.5)*4.25, v[:10],width=4.08, label=name, color=fill,edgecolor=edge,linewidth=.45,zorder=3)
    b.bar(i,v[10],width=.73,color=fill,edgecolor=edge,linewidth=.45,zorder=3)
    b.text(i,v[10]+1.1,f'{v[10]:.1f}%',ha='center',va='bottom',fontweight='bold',fontsize=10.6)
for ax in (a,b):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=2.4,width=.6,pad=3)
    ax.grid(axis='y',color='#D6DFE6',lw=.52,zorder=0)
a.set(xlim=(0,100),ylim=(0,14),xticks=np.arange(0,101,10),yticks=np.arange(0,15,2))
a.set_ylabel('Share of all draws (%)',labelpad=5)
a.set_xlabel(r'Equivalent initiation time, $t_{\mathrm{eq}}$ (years)',labelpad=5)
b.set(xlim=(-.62,1.62),ylim=(0,60),yticks=np.arange(0,61,10))
b.set_xticks([0,1],['Mean',r'$q_{10}$'])
b.set_xlabel('At 100 years',labelpad=5)
a.legend(loc='upper right',frameon=False,prop={'weight':'bold','size':9.4},
         handlelength=1.2,handletextpad=.45)
b.set_title('Share at the cap (%)',fontsize=10.6,fontweight='bold',pad=6)
a.text(-.12,1.08,'(c)',transform=a.transAxes,fontsize=13,fontweight='bold',va='bottom')
fig.subplots_adjust(left=.085,right=.987,top=.86,bottom=.207,wspace=.265)
for suffix in ['svg','png']:
    fig.savefig(ROOT/f'R2_saturation.{suffix}',dpi=600,facecolor='white')
plt.close(fig)
