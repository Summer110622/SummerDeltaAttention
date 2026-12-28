"""Plot paired differences with pointwise 95% intervals; from saved rows only."""
from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
def plot():
    prime=pd.read_csv(root/'data/primary.csv')
    last=pd.read_csv(root/'data/robust_ci.csv').query("contrast=='cap'").set_index('sigma').loc[[0,.4,1.,1.5,-1.]]
    mpl.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                          'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.45))
    for ax,tit,df,items in [(axes[0],'A   Fixed gate   /   64 seeds',prime,
                           [f'{n:,}   ·   '+('IID' if a==0 else 'linear') for n,a in zip(prime.n,prime.alpha)]),
                        (axes[1],'B   Adaptive prior   /   32 seeds',last,
                           ['0','0.4','1.0','1.5','Mixed'])]:
        y=np.arange(len(df))
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#d4dee4',lw=.5)
        ax.axvline(0,lw=.9,color='#394962')
        for i,(_,r) in enumerate(df.iterrows()):
            color='#00786f' if r.gain>0 else '#ba462a'
            ax.plot([r.low,r.high],[i,i],lw=1.65,color=color)
            ax.scatter(r.gain,i,s=28,facecolor=color,edgecolor='white',linewidth=.6,zorder=5)
        ax.set_yticks(y,items)
        ax.set_ylim(len(df)-.5,-.55)
        ax.tick_params(length=0,pad=3,labelsize=7.5)
        ax.set_title(tit,loc='left',fontsize=9,color='#1e3247',weight='bold',pad=6)
        ax.set_xlabel('MSE of K minus MSE of P',labelpad=5,fontsize=8)
    axes[0].set_xlim(-.003,.072)
    axes[0].set_xticks([0,.02,.04,.06])
    axes[1].set_xlim(-.008,.038)
    axes[1].set_xticks([0,.01,.02,.03])
    fig.subplots_adjust(wspace=.35,left=.157,right=.978,top=.86,bottom=.22)
    fig.savefig(root.parents[1]/'papers/v3/comparisons.pdf',metadata={'CreationDate':None})
    plt.close(fig)
if __name__=='__main__': plot()

def original_figure():
    df=pd.read_csv(root.parent/'summary_results.csv')
    d=df.query("n==512 and noise==0 and retention==.5").set_index('method')
    names=['Zero predictor','No-decay DeltaNet (calibrated beta)','KDA channel-gated proxy','Archive softmax (same retained KV)','Indexed KV (zero fallback)','SDA v5-Gated (calibrated)','Full KV softmax (sharp)']
    labels=['Zero','Delta','Decay proxy','Archive softmax','KV','SDA-5','Full softmax']
    d=d.loc[names]
    fig,ax=plt.subplots(figsize=(3.45,2.05))
    for j,(_,r) in enumerate(d.iterrows()):
        ax.errorbar(r.mean_mse,j,xerr=r['sem'],fmt='o',ms=4,capsize=2,lw=1,color=('#b34125' if j==5 else '#126877'))
    ax.set_yticks(range(len(d)),[f'{s}  ({int(x)})' for s,x in zip(labels,d.memory_kib)],fontsize=7)
    ax.set_ylim(len(d)-.5,-.5)
    ax.set_xlim(-.04,1.04)
    ax.tick_params(length=0,pad=3,labelsize=7)
    ax.grid(axis='x',lw=.45,color='#b4c6cd')
    ax.set_xlabel('MSE    /    payload in KiB in parentheses',fontsize=7.5)
    fig.subplots_adjust(left=.39,bottom=.22,right=.965,top=.97)
    fig.savefig(root.parents[1]/'papers/v3/baseline.pdf',metadata={'CreationDate':None})
    plt.close(fig)
if __name__=='__main__': original_figure()
