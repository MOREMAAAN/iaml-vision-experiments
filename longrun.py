"""Paired epoch-budget experiment. Fixed splits, independent optimizer schedules."""
import os,sys,time,hashlib,json,argparse
from pathlib import Path
from fetch import D
ROOT=Path(os.environ.get('IAML_STUDY',D.parent/('duration_check' if '--smoke' in sys.argv else 'duration')))
if '--smoke' in sys.argv and ROOT.name!='duration_check': ROOT=ROOT/'duration_check'
ROOT=ROOT.resolve()
os.environ['IAML_OUT']=str(ROOT)
from common import *
import classify as c
import represent as r
import human as h

PLANS={'1':[(a+'-'+str(n)+'-RI',12,96) for a in ('R18','DeiT') for n in (20,100)],
       '2':[('SimCLR-0.2',20,160),('SimCLR-0.5',20,160),('Sup-500',35,210)],
       '4':[('U1',22,132),('U2',22,132),('SegFormer',22,132),('HeatFlip',35,210)]}
SEEDS=[20261231,20270101,20270102]
def load_group(group):
    rng=np.random.default_rng(SEED)
    if group=='1':
        x,y,files=c.data('train');v,t,ids=c.data('val')
        small=tensor(np.concatenate([rng.choice(j,round(len(j)*.2),False) for a in range(10)
                    if len(j:=np.flatnonzero(y.cpu().numpy()==a))]))
        write('q1_split',dict(small=[files[i] for i in small.tolist()],full=len(y),validation=len(t)))
        return x,y,v,t,small
    if group=='2':
        u,x,y,v,t=r.dataset()
        order=[rng.permutation(np.flatnonzero(y.cpu().numpy()==k)) for k in range(10)]
        splits={str(n):tensor(np.concatenate([a[:n] for a in order])) for n in ([3,5,10] if SMOKE else [10,50,500])}
        write('q2_split',{n:j.tolist() for n,j in splits.items()})
        return u,x,y,v,t,splits
    x,y,u,k,tr=h.load('train');v,t,d,b,va=h.load('val')
    write('q4_split',dict(train=tr,val=va))
    return (x,y),(v,t),(u,k),(d,b)

def classification(data,name,n,s,dest):
    x,y,v,t,small=data
    arch,frac,_=name.split('-')
    idx=small if frac=='20' else torch.arange(len(y),device=DEV)
    seed(s);m=c.net(arch,False)
    opt=torch.optim.AdamW(m.parameters(),lr=5e-4,weight_decay=.02)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n)
    hist=[];scores={}
    for ep in range(1,n+1):
        m.train();loss=acc=0
        for j in batches(len(idx),128):
            k=idx[j];opt.zero_grad(set_to_none=True)
            with amp():
                z=m(flip(scale(x[k])));l=F.cross_entropy(z,y[k])
            l.backward();opt.step()
            loss+=len(j)*l.item();acc+=(z.argmax(1)==y[k]).sum().item()
        sch.step();va,vl,_=c.evaluate(m,v,t)
        hist.append(dict(train_loss=loss/len(idx),val_loss=vl,train_acc=acc/len(idx),val_acc=va))
        print(name,ep,hist[-1],flush=True)
        if ep in (n,48):
            scores[str(ep)]=dict(top1=va,**{key:c.evaluate(m,v,t,p)[0] for p,key in
                                    [(.1,'mask10'),(.3,'mask30'),(4,'shuffle4')]})
    torch.save(m.state_dict(),dest/(name+'.pt'))
    return scores,hist

@torch.no_grad()
def probe(enc,head,sup,x,y,v,t,splits):
    te,_=r.features(enc,v)
    if sup:return dict(top1=(head(te).argmax(1)==t).float().mean().item())
    tr,_=r.features(enc,x);ans={};truth=t.cpu().numpy()
    for k,j in splits.items():
        z=tr[j];lab=y[j]
        lp=r.make_pipeline(r.StandardScaler(),r.LogisticRegression(max_iter=2000,C=1.))
        lp.fit(z.cpu().numpy(),lab.cpu().numpy())
        near=(F.normalize(te)@F.normalize(z).T).topk(20).indices
        knn=F.one_hot(lab[near],10).sum(1).argmax(1)
        ans['linear'+k]=lp.score(te.cpu().numpy(),truth)
        ans['knn'+k]=(knn==t).float().mean().item()
    centers=torch.stack([F.normalize(F.normalize(tr[y==j]).mean(0),dim=0) for j in range(10)])
    distances=(1-F.normalize(te)@centers.T).cpu().numpy()
    auc=[r.roc_auc_score(truth!=j,distances[:,j]) for j in range(10)]
    ans.update(airplane=auc[0],macro=np.mean(auc))
    return ans

def representation(data,name,n,s,dest):
    u,x,y,v,t,splits=data
    sup=name.startswith('Sup')
    j=splits['10' if SMOKE else '500']
    scores={}
    def checkpoint(ep,enc,head):
        if ep==n or (n>35 and ep==n//2):
            enc.eval();head.eval()
            scores[str(ep)]=probe(enc,head,sup,x,y,v,t,splits)
            enc.train();head.train()
    _,_,hist=r.fit(name,'Sup' if sup else 'CLR',x[j] if sup else u,y[j] if sup else None,
                   .2 if sup else float(name.split('-')[1]),n,s,dest,checkpoint)
    return scores,hist

def person(data,name,n,s,dest):
    tr,va,pt,pv=data
    seg=name!='HeatFlip'
    seed(s)
    m={'U1':lambda:h.UNet(1),'U2':lambda:h.UNet(2),'SegFormer':h.Seg,'HeatFlip':lambda:h.Pose(False)}[name]()
    out,hist,_=h.train(name,m,tr if seg else pt,va if seg else pv,seg,not seg,n,s,dest)
    return {str(j):hist[j-1] for j in ([n//2,n] if n>35 else [n])},hist

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--groups',default='124',choices=['1','2','4','124'])
    args=parser.parse_args()
    info('duration')
    digests={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    plan=dict(split_seed=SEED,seeds=SEEDS,epochs=PLANS,smoke=SMOKE,sources=digests)
    if (OUT/'plan.json').exists() and json.loads((OUT/'plan.json').read_text())!=json.loads(json.dumps(plan)):
        raise ValueError('Different experiment in output directory. Set IAML_STUDY to a new directory.')
    write('plan',plan)
    for group in args.groups:
        jobs=[]
        for s in SEEDS[:1] if SMOKE else SEEDS:
            for name,short,long in PLANS[group]:
                for n in ([1] if SMOKE else [short,long]):
                    key=f'q{group}_{name}_{s}_{n}'
                    if not (OUT/(key+'.json')).exists():jobs.append((name,n,s,key))
        if not jobs:continue
        data=load_group(group)
        for name,n,s,key in jobs:
            print('START',key,time.ctime(),flush=True)
            begin=time.monotonic()
            dest=OUT/'weights'/str(s)/str(n);dest.mkdir(exist_ok=True,parents=True)
            scores,hist={'1':classification,'2':representation,'4':person}[group](data,name,n,s,dest)
            sync()
            sha=hashlib.sha256((dest/(name+'.pt')).read_bytes()).hexdigest()
            write(key,dict(group=group,name=name,epochs=n,seed=s,seconds=time.monotonic()-begin,
                           scores=scores,history=hist,weight_sha256=sha,smoke=SMOKE))
            print('DONE',key,round(time.monotonic()-begin,1),flush=True)
        del data
        if DEV=='cuda':torch.cuda.empty_cache()
    print('FINISHED',flush=True)
if __name__=='__main__':main()

