"""Equalize normal-class supervision. Additional diagnostics use frozen features only."""
from represent import *
if __name__=='__main__':
    u,x,y,v,t=dataset()
    del u
    rows={}
    for name in ['AE','SimCLR-0.2','SimCLR-0.5']:
        m=encoder().to(DEV)
        m.load_state_dict(torch.load(W/(name+'.pt'),map_location=DEV,weights_only=True)['encoder'])
        m.eval();tr=F.normalize(features(m,x)[0]);te=F.normalize(features(m,v)[0]);auc=[]
        for k in range(10):
            c=F.normalize(tr[y==k].mean(0),dim=0)
            auc.append(roc_auc_score((t!=k).cpu().numpy(),(1-te@c).cpu().numpy()))
        # Mean cosine for all ordered, distinct pairs without materializing an N by N matrix.
        def dotpairs(a):return a.sum(0).square().sum()-a.square().sum()
        same=sum(dotpairs(te[t==k]) for k in range(10))
        ns=sum(int((t==k).sum())*(int((t==k).sum())-1) for k in range(10))
        between=(dotpairs(te)-same)/(len(t)*(len(t)-1)-ns)
        rows[name]=dict(per_class=auc,macro=np.mean(auc),within=float(same/ns),between=float(between),gap=float(same/ns-between))
    write('q2_control',rows)
