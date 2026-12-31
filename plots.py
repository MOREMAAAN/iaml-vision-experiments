import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import json
import os
from fetch import D
R=Path(os.getenv('IAML_OUT',D.parent/'results'))
def data(n):return json.loads((R/(n+'.json')).read_text())
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'.88','grid.linewidth':.4,'axes.axisbelow':True,'font.family':'DejaVu Sans'})
def save(n):
    plt.tight_layout();plt.savefig(R/(n+'.png'),dpi=220,bbox_inches='tight');plt.close()
def q1():
    l=data('q1_history');fig,axs=plt.subplots(2,2,figsize=(8,4.6),sharex=True)
    for c,arch in enumerate(['R18','DeiT']):
        for i,setting in enumerate(['20-RI','20-FT','100-RI','100-FT']):
            rows=l[arch+'-'+setting]
            for r,key in enumerate(['train_loss','val_acc']):
                ax=axs[r,c]
                ax.plot(range(1,13),[v[key]*(100 if r else 1) for v in rows],color=['.47','.47','k','k'][i],ls=['--','-','--','-'][i],marker='o' if i>=2 else 's',ms=2,lw=1.1,label=setting)
                ax.set_xticks([1,3,6,9,12]);ax.set_ylim((0,105) if r else (0,2.6))
                if not c:ax.set_ylabel('Val Top-1 (%)' if r else 'Train CE')
                if not r:ax.set_title('ResNet-18' if c==0 else 'DeiT-Tiny')
                else:ax.set_xlabel('Epoch')
    axs[0,0].legend(ncol=2,fontsize=8,frameon=False);save('fit1')
def q2():
    l=data('q2_history')
    f,axs=plt.subplots(1,3,figsize=(8,2.35))
    for a,grp in zip(axs,['AE','SimCLR','Sup']):
        i=0
        for label,rows in l.items():
            if label.startswith(grp):
                a.plot(range(1,len(rows)+1),[r['loss'] for r in rows],label=label,color='k',lw=1.25,ls=['-','--',':'][i]);i+=1
        a.legend(fontsize=7,frameon=False);a.set_xlabel('Epoch')
    axs[0].set_ylabel('Loss');save('fit2')
    f,axs=plt.subplots(1,3,figsize=(9,3.3))
    for a,name in zip(axs,['AE','SimCLR-0.2','SimCLR-0.5']):
        d=np.load(R/(name+'.npz'))
        a.scatter(*d['xy'].T,c=d['y'],cmap='tab10',s=1.1,alpha=.88)
        a.axis('off');a.set_title(name)
        for k in range(10):
            a.text(*np.median(d['xy'][d['y']==k],axis=0),str(k),ha='center',va='center',size=7,bbox=dict(facecolor='white',edgecolor='.5',boxstyle='circle,pad=.15'))
    save('repr')
def q4():
    h=data('q4_history')
    f,axs=plt.subplots(1,2,figsize=(8,2.7))
    for a,grp,key,title in zip(axs,[['U1','U2','SegFormer'],['Coord','Heat','HeatFlip']],['Dice','all0.1'],['Validation Dice','PCK@0.1']):
        for i,n in enumerate(grp):
            a.plot(range(1,len(h[n])+1),[r[key]*100 for r in h[n]],ls=['--',':','-'][i],color=['.4','k','k'][i],label=n)
        a.set_ylabel(title+' (%)');a.legend(fontsize=8,frameon=False);a.set_xlabel('Epoch')
    save('fit4')
if __name__=='__main__':
    for i,fn in [(1,q1),(2,q2),(4,q4)]:
        if (R/f'q{i}_history.json').exists():fn()

