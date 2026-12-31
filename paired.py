"""Pairwise accuracy gaps and examples, using saved full-data classifiers."""
from classify import *
from scipy.stats import binomtest
if __name__=='__main__':
    v,t,ids=data('val');preds={};nets={}
    for a in ['R18','DeiT']:
        m=net(a,False)
        m.load_state_dict(torch.load(W/(a+'-100-FT.pt'),map_location=DEV,weights_only=True))
        nets[a]=m.eval()
        preds[a]=np.stack([evaluate(m,v,t,p)[2].cpu().numpy() for p in [0,.1,.3,4]])
    y=t.cpu().numpy();r=preds['R18']==y;d=preds['DeiT']==y
    rows=[];rng=np.random.default_rng(SEED)
    for i in range(4):
        plus=int((d[i]&~r[i]).sum());minus=int((r[i]&~d[i]).sum())
        dif=d[i].astype(float)-r[i]
        boot=np.concatenate([dif[rng.integers(len(y),size=(200,len(y)))].mean(1) for _ in range(25)])
        rows.append(dict(only_deit=plus,only_r18=minus,delta=dif.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.))
    write('q1_paired',rows)
    names=['tench','springer','player','saw','church','horn','truck','pump','golf ball','parachute']
    ix=[];used=set()
    for mask in [r[0]&d[0],r[0]&~d[0],~r[0]&d[0],~r[0]&~d[0]]:
        cand=rng.permutation(np.flatnonzero(mask))
        if len(cand):
            i=next((j for j in cand if y[j] not in used),cand[0]);ix.append(i);used.add(y[i])
    fig,axs=plt.subplots(len(ix),3,figsize=(7,len(ix)*2.3),squeeze=False)
    for col,a in enumerate(['Truth','R18','DeiT']):
        if col:heat=maps(nets[a],v[ix],col==1)
        for k,i in enumerate(ix):
            ax=axs[k,col];ax.imshow(v[i].permute(1,2,0).cpu());ax.axis('off')
            if col:ax.imshow(heat[k],alpha=.48,cmap='inferno')
            ax.set_title(a+' / '+names[y[i] if not col else preds[a][0,i]],fontsize=10)
    savefig('q1_cross')
    write('q1_cross_ids',[ids[j] for j in ix])
    np.savez(OUT/'q1_pred.npz',truth=y,**preds)
