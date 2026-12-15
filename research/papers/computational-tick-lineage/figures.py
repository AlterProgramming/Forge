"""Regenerate the four manuscript figures from the included tables and traces."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
O=ROOT/'figures';O.mkdir(exist_ok=True)
NAVY='#162C43';TEAL='#00746E';RUST='#AD482B';GRAY='#516578';LIGHT='#D7E1E5'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':NAVY,
'text.color':NAVY,'axes.edgecolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY,
'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.6,
'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
def save(fig,name):
    fig.savefig(O/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(O/(name+'.png'),dpi=230)
    plt.close(fig)
def setup(ax):
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',color=LIGHT,lw=.6,zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.tick_params(axis='x',length=3,pad=3)
p=pd.read_csv(D/'pairs.csv')
u=p[(p.cp==632730000)&(p.seed==832)&(p.case==5)&(p.amp==1e-6)].iloc[0]
with np.load(next((D/'ticks').glob('pairs-240-*.npz'))) as f:
    d=f['distance'][np.flatnonzero(f['pair']==u.name)[0]]
T=np.arange(1,1681)
fig,ax=plt.subplots(figsize=(6.55,2.43));fig.subplots_adjust(left=.108,right=.953,bottom=.207,top=.87)
setup(ax);ax.set_yscale('log');ax.set_ylim(1e-7,10)
ax.set_yticks([1e-6,1e-4,1e-2,1]);ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlim(0,1680);ax.set_xticks(np.arange(0,1681,210))
ax.plot(T,d,c=NAVY,lw=.77,zorder=3)
ax.set_xlabel('Ticks under identical subsequent inputs',labelpad=4)
ax.set_ylabel('State distance',labelpad=4)
ax.axvline(u.tH,ls='--',color=TEAL,lw=.85);ax.axvline(u.tR,ls=':',color=RUST,lw=.95)
def point(t,c,xy,txt,ha='left'):
    ax.scatter([t],[d[t-1]],c=c,s=24,zorder=5,edgecolors='white',linewidths=.55)
    ax.annotate(txt,xy=(t,d[t-1]),xytext=xy,ha=ha,va='center',color=c,fontsize=8.1,
        fontweight='bold',arrowprops=dict(arrowstyle='-',color=c,lw=.8,shrinkB=3))
point(305,TEAL,(135,.32),'305\nRead index','center')
point(376,RUST,(495,2.3e-4),'376   Route')
point(630,NAVY,(740,3e-5),'630   First answer change')
point(867,NAVY,(1045,28),'867   Peak distance 2.63')
save(fig,'01-trajectory')
# First events among all eight local pairs with a displacement at the smallest scale.
a=p[(p.amp==1e-6)&p.tH.notna()].sort_values('tH')
fig,ax=plt.subplots(figsize=(6.55,2.65));fig.subplots_adjust(left=.22,right=.957,bottom=.197,top=.846)
setup(ax);ax.grid(False);y=np.arange(len(a))
ax.set_yticks(y,[f'{"A" if r.cp==651000000 else "B"}   {int(r.seed)}   {int(r["case"])}' for _,r in a.iterrows()])
ax.set_ylim(7.6,-.65);ax.set_xlim(0,1680);ax.set_xticks(np.arange(0,1681,210))
ax.grid(axis='x',color=LIGHT,lw=.55)
ax.hlines(y,0,1680,lw=.45,color=LIGHT,zorder=0)
ax.hlines(y,a.tH,a.tR,lw=1.65,color=GRAY,zorder=2)
ax.scatter(a.tH,y,c=TEAL,marker='o',s=27,zorder=4,label='First read mismatch')
ax.scatter(a.tR,y,c=RUST,marker='D',s=20,zorder=4,label='First route mismatch')
ax.scatter(a.t_01,y,s=38,marker='|',c=NAVY,linewidths=1.4,zorder=5,label='Distance reaches 0.1')
ax.text(-.022,1.114,'Model   Seed   Case',transform=ax.transAxes,ha='right',va='center',fontsize=7.7,fontweight='bold',color=GRAY)
h,lab=ax.get_legend_handles_labels()
ax.legend([h[i] for i in [0,2,1]],[lab[i] for i in [0,2,1]],ncol=3,frameon=False,fontsize=7.65,
          loc='center',bbox_to_anchor=(.5,1.112),handletextpad=.25,columnspacing=1.05)
ax.set_xlabel('Ticks after the perturbation',labelpad=4)
save(fig,'02-first-events')
# Paired one-tick replays ordered by unconstrained gap.
q=pd.read_csv(D/'replay.csv').sort_values('replay')
fig,ax=plt.subplots(figsize=(6.55,2.65));fig.subplots_adjust(left=.116,right=.965,bottom=.205,top=.855)
setup(ax);x=np.arange(1,24);ax.set_yscale('log');ax.set_ylim(1e-7,.6);ax.set_xlim(.3,23.7)
ax.set_yticks([1e-7,1e-5,1e-3,1e-1]);ax.yaxis.set_minor_locator(NullLocator())
ax.set_xticks([1,4,7,10,13,16,19,23])
ax.vlines(x,q.restored_B,q.replay,color='#9DB4BD',lw=.9)
ax.scatter(x,q.replay,s=21,c=NAVY,zorder=3,label='Original indices')
ax.scatter(x,q.restored_B,s=23,c=TEAL,marker='D',zorder=4,label='Baseline index restored')
ax.scatter(x,np.maximum(q.err_A,q.err_B),s=23,marker='x',c=RUST,zorder=5,lw=.95,label='Larger replay error')
ax.set_xlabel('Replay, ordered by original distance',labelpad=4);ax.set_ylabel('State distance',labelpad=4)
ax.legend(loc='center',bbox_to_anchor=(.5,1.104),ncol=3,frameon=False,fontsize=8,columnspacing=1.4,handletextpad=.25)
save(fig,'03-replay')
with np.load(D/'zero_window.npz') as f:
    x=f['alternate'].astype(float)-f['baseline'].astype(float)
t=np.arange(1,36);dist=np.linalg.norm(x.reshape(35,-1),axis=1)
fig,ax=plt.subplots(figsize=(6.55,2.17));fig.subplots_adjust(left=.115,right=.965,bottom=.243,top=.938)
setup(ax);ax.set_xlim(.5,35.5);ax.set_ylim(-.055,1.0)
ax.axvspan(17.5,26.5,color='#DEEFEC',zorder=-1)
ax.plot(t,dist*1e6,lw=1.1,marker='o',markersize=3,color=NAVY,clip_on=False)
ax.set_xticks([1,5,10,15,18,22,26,30,35])
ax.text(22,.83,'Equal vectors',ha='center',va='center',fontsize=8.5,color=TEAL,fontweight='bold')
ax.text(22,.68,'Ticks 18 to 26',ha='center',va='center',fontsize=8,color=TEAL)
ax.scatter([27],[dist[26]*1e6],color=RUST,s=23,zorder=5)
ax.annotate('27   Region 5',xy=(27,dist[26]*1e6),xytext=(27.2,.67),fontsize=8.0,
            color=RUST,fontweight='bold',arrowprops=dict(arrowstyle='-',color=RUST,lw=.8))
ax.set_ylabel(r'Distance  ($\times 10^{-6}$)',labelpad=5);ax.set_xlabel('Ticks after the perturbation',labelpad=4)
save(fig,'04-equal-states')
