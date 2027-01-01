"""STL-10: tied architecture and nested label budgets."""
from common import *
from sklearn.metrics import roc_curve,roc_auc_score
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
def dataset():
    if SMOKE: # Synthetic shape checks are kept in a different directory.
        def fake(n):return torch.randint(256,(n,3,96,96),dtype=torch.uint8,device=DEV)
        return fake(64),fake(100),torch.arange(10,device=DEV).repeat(10),fake(80),torch.arange(10,device=DEV).repeat(8)
    root=D/'stl10_binary'
    def load(part,idx):
        arr=np.memmap(root/(part+'_X.bin'),dtype='uint8',mode='r').reshape(-1,3,96,96)
        return tensor(arr[idx].transpose(0,1,3,2))
    def labels(part):return tensor(np.fromfile(root/(part+'_y.bin'),dtype='uint8').astype('int64')-1)
    idx=np.random.default_rng(SEED).choice(100000,20000,False)
    np.save(OUT/'q2_unlabeled.npy',idx)
    if (root/'selected.bin').exists():
        assert np.array_equal(np.fromfile(root/'selected_indices.bin',dtype='<i8'),idx)
        a=np.memmap(root/'selected.bin',dtype='uint8',mode='r').reshape(len(idx),3,96,96)
        u=tensor(a.transpose(0,1,3,2))
    else:u=load('unlabeled',idx)
    return u,load('train',slice(None)),labels('train'),load('test',slice(None)),labels('test')
def encoder():
    layers=[]
    for a,b in [(3,32),(32,64),(64,128),(128,192)]:
        layers+=[nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                 nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()]
    return nn.Sequential(*layers)
def head(method):
    if method=='AE':
        l=[]
        for a,b in [(192,128),(128,64),(64,32),(32,3)]:
            l.append(nn.ConvTranspose2d(a,b,4,2,1))
            if b!=3:l.extend([nn.BatchNorm2d(b),nn.ReLU()])
        return nn.Sequential(*l,nn.Sigmoid())
    if method=='Sup':return nn.Linear(192,10)
    return nn.Sequential(nn.Linear(192,192),nn.BatchNorm1d(192),nn.ReLU(),nn.Linear(192,64))
def augment(x):
    x=flip(x);n=len(x)
    r=lambda:torch.rand(n,1,1,1,device=DEV)
    # Independent crop, translation and photometric transform for every sample.
    s=.65+.35*r()
    g=torch.linspace(-1,1,96,device=DEV)
    grid=torch.stack(torch.meshgrid(g,g,indexing='xy'),-1)[None]*s+(1-s)*(torch.rand(n,1,1,2,device=DEV)*2-1)
    x=F.grid_sample(x,grid,align_corners=True)
    mean=x.mean(1,keepdim=True)
    return ((x-mean)*torch.where(r()<.2,0.,.3+1.4*r())+mean+.4*r()-.2).clamp(0,1)
def fit(name,method,x,y=None,tau=.2,epochs=None,train_seed=SEED,dest=W,checkpoint=None):
    seed(train_seed);enc=encoder().to(DEV);h=head(method).to(DEV)
    opt=torch.optim.AdamW([*enc.parameters(),*h.parameters()],lr=.002)
    epochs=1 if SMOKE else (epochs or (35 if method=='Sup' else 20))
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    hist=[]
    for ep in range(epochs):
        total=0
        for j in batches(len(x),256):
            a=x[j].float()/255
            with amp():
                if method=='AE':loss=F.mse_loss(h(enc(a)),a)
                elif method=='Sup':loss=F.cross_entropy(h(enc(augment(a)).mean((2,3))),y[j])
                else:
                    views=torch.cat([augment(a),augment(a)])
                    z=F.normalize(h(enc(views).mean((2,3))).float())
                    scores=(z@z.T).float()/tau
                    scores.fill_diagonal_(-1e8)
                    targets=torch.arange(len(scores),device=DEV).roll(len(j))
                    loss=F.cross_entropy(scores,targets)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            total+=loss.item()*len(j)
        sch.step();hist.append(dict(loss=total/len(x)));print(name,ep+1,hist[-1])
        if checkpoint is not None:checkpoint(ep+1,enc,h)
    torch.save({'encoder':enc.state_dict(),'head':h.state_dict()},dest/(name+'.pt'))
    return enc.eval(),h.eval(),hist
@torch.no_grad()
def features(enc,x,h=None):
    out=[];score=[]
    for a in x.split(256):
        v=a.float()/255;z=enc(v);out.append(z.mean((2,3)))
        if h is not None:score.append((v-h(z)).square().mean((1,2,3)))
    return torch.cat(out),torch.cat(score) if score else None
def main():
    info('q2');u,x,y,v,t=dataset();rng=np.random.default_rng(SEED)
    order=[rng.permutation(np.flatnonzero(y.cpu().numpy()==k)) for k in range(10)]
    splits={str(n):tensor(np.concatenate([a[:n] for a in order])) for n in ([3,5,10] if SMOKE else [10,50,500])}
    write('q2_split',{n:j.tolist() for n,j in splits.items()})
    results={};history={};roc={};truth=t.cpu().numpy();bench={}
    for name,tau in [('AE',0.),('SimCLR-0.2',.2),('SimCLR-0.5',.5)]:
        enc,h,history[name]=fit(name,'AE' if not tau else 'CLR',u,tau=tau)
        bench[name]=measure(enc,lambda:enc(v[:1].float()/255))
        tr,_=features(enc,x);te,err=features(enc,v,h if not tau else None)
        for n,j in splits.items():
            z=tr[j];lab=y[j]
            lp=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1.))
            lp.fit(z.cpu().numpy(),lab.cpu().numpy())
            near=(F.normalize(te)@F.normalize(z).T).topk(20).indices
            knn=F.one_hot(lab[near],10).sum(1).argmax(1)
            results[name+'-'+n]=dict(linear=lp.score(te.cpu().numpy(),truth),knn=(knn==t).float().mean().item())
        center=F.normalize(F.normalize(tr[y==0]).mean(0),dim=0)
        scores=(err if not tau else 1-F.normalize(te)@center).cpu().numpy()
        roc[name]=scores
        points=TSNE(n_components=2,random_state=SEED,perplexity=30,max_iter=700,init='pca',learning_rate='auto').fit_transform(te.cpu().numpy())
        np.savez(OUT/(name+'.npz'),xy=points,y=truth,anomaly=scores)
        plt.figure(figsize=(5,4));plt.scatter(*points.T,c=truth,s=3,cmap='tab10');plt.axis('off');plt.title(name);savefig('q2_'+name)
    for n,j in splits.items():
        enc,h,history['Sup-'+n]=fit('Sup-'+n,'Sup',x[j],y[j])
        z,_=features(enc,v)
        results['Sup-'+n]=dict(top1=(h(z).argmax(1)==t).float().mean().item())
    plt.figure(figsize=(4,4))
    for name,s in roc.items():
        fpr,tpr,_=roc_curve(truth!=0,s)
        auc=roc_auc_score(truth!=0,s)
        results[name]=dict(AUROC=auc,**bench[name])
        plt.plot(fpr,tpr,label=f'{name}  {auc:.3f}',color='k',ls=['-','--',':'][list(roc).index(name)])
    plt.plot([0,1],[0,1],color='.75');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.legend(fontsize=8);savefig('q2_ROC')
    write('q2_scores',results);write('q2_history',history)
    for i,family in enumerate(['AE','SimCLR','Sup']):curve('q2_loss'+str(i),{k:b for k,b in history.items() if k.startswith(family)},'loss')
if __name__=='__main__':main()

