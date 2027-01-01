"""Rebuild trajectory plots directly from complete duration records."""
from pathlib import Path
import argparse,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from compare import verify
def render(root):
    plan,rec=verify(root)
    short={k:a for cases in plan['epochs'].values() for k,a,b in cases}
    long={k:b for cases in plan['epochs'].values() for k,a,b in cases}
    def line(ax,model,metric,label,style='-',color='k',percent=True):
        n=long[model]
        vals=np.array([[d[metric] for d in rec[model,s,n]['history']] for s in plan['seeds']])*(100 if percent else 1)
        x=np.arange(1,n+1)
        y=vals.mean(0)
        sd=vals.std(0,ddof=1)
        ax.fill_between(x,y-sd,y+sd,color='k',alpha=.09,lw=0)
        ax.plot(x,y,style,c=color,label=label,lw=1.1)
        ax.set_xlim(1,n)
        ax.set_xticks([1,n//4,n//2,3*n//4,n])
        ax.axvline(n//2,color='.65',linewidth=.6,linestyle=':')
        ax.set_xlabel('Epoch')
    def finish(fig,name):
        for ax in fig.axes:
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',lw=.35,c='.82')
            ax.legend(fontsize=8,loc='best',frameon=False)
        fig.tight_layout()
        fig.savefig(root/(name+'.png'),bbox_inches='tight',dpi=260)
        plt.close(fig)
    plt.rcParams.update({'font.size':9,'axes.titleweight':'bold','axes.linewidth':.7,'font.family':'DejaVu Sans'})
    f,a=plt.subplots(1,2,figsize=(8.5,2.75),sharey=True)
    for ax,pct in zip(a,['20','100']):
        ax.set_title(pct+'% of training data')
        for model,ls,color in [('R18','-','k'),('DeiT','--','.28')]:
            line(ax,model+'-'+pct+'-RI','val_acc',model,ls,color)
        ax.set_ylim(0,100)
    a[0].set_ylabel('Val Top-1 (%)')
    finish(f,'length1')
    f,a=plt.subplots(1,3,figsize=(8.5,2.55))
    for ax,k,lab in zip(a,['SimCLR-0.2','SimCLR-0.5','Sup-500'],['SimCLR, T = 0.2','SimCLR, T = 0.5','Supervised, 500 / class']):
        ax.set_title(lab);line(ax,k,'loss','Train loss',percent=False)
    a[0].set_ylabel('Objective')
    finish(f,'length2')
    f,a=plt.subplots(1,2,figsize=(8.5,2.8))
    for m,ls,g in [('U1','-','k'),('U2','--','.25'),('SegFormer','-.','.5')]:
        line(a[0],m,'Dice',m,ls,g)
    a[0].set_ylabel('Dice (%)');a[0].set_title('Foreground segmentation')
    for key,lab,ls,g in [('all0.05','PCK@0.05','-','k'),('all0.1','PCK@0.1','--','.35')]:
        line(a[1],'HeatFlip',key,lab,ls,g)
    a[1].set_ylabel('PCK (%)');a[1].set_title('Heatmap with flip augmentation')
    finish(f,'length4')
if __name__=='__main__':
    data=Path(os.environ.get('IAML_DATA',Path(__file__).resolve().parents[1]/'data'))
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('IAML_STUDY',data.parent/'duration')))
    render(parser.parse_args().root)

