"""Factorial Imagenette experiment. All interventions use the same val IDs."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import timm
from safetensors.torch import load_file
def data(split):
    ds=tv.datasets.ImageFolder(D/'imagenette2-160'/split)
    files=[(p,y) for p,y in ds.samples if not Path(p).name.startswith('.')]
    if SMOKE:files=[a for y in range(10) for a in [v for v in files if v[1]==y][:5]]
    with ThreadPoolExecutor(6) as ex:
        x=np.stack(list(ex.map(lambda a:cv2.resize(image(a[0]),(224,224)),files)))
    return tensor(x).permute(0,3,1,2),tensor([a[1] for a in files]),[Path(a[0]).name for a in files]
def net(arch,pre):
    if arch=='R18':
        m=tv.models.resnet18()
        if pre:m.load_state_dict(torch.load(D/'resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
        m.fc=nn.Linear(512,10)
    else:
        m=timm.create_model('deit_tiny_patch16_224',pretrained=False)
        if pre:m.load_state_dict(load_file(D/'deit/model.safetensors'))
        m.reset_classifier(10)
    return m.to(DEV)
def perturb(x,p,start):
    if p==0:return x
    g=torch.Generator(device=DEV).manual_seed(SEED+start)
    n,c,h,w=x.shape
    if p==4:
        z=x.reshape(n,c,4,56,4,56).permute(0,2,4,1,3,5).reshape(n,16,c,56,56)
        z=z[torch.arange(n,device=DEV)[:,None],torch.rand(n,16,device=DEV,generator=g).argsort(1)]
        return z.reshape(n,4,4,c,56,56).permute(0,3,1,4,2,5).reshape_as(x)
    s=round(h*p**.5)
    t=torch.randint(h-s+1,(n,2,1,1),generator=g,device=DEV)
    ax=torch.arange(h,device=DEV)
    a,b=ax[:,None]-t[:,0],ax[None,:]-t[:,1]
    return x.masked_fill(((a>=0)&(a<s)&(b>=0)&(b<s))[:,None],0)
@torch.no_grad()
def evaluate(m,x,y,p=0):
    m.eval();pred=[];loss=0
    for j in batches(len(x),128,False):
        z=m(perturb(scale(x[j]),p,int(j[0])))
        loss+=F.cross_entropy(z,y[j],reduction='sum').item()
        pred.append(z.argmax(1))
    pred=torch.cat(pred)
    return (pred==y).float().mean().item(),loss/len(y),pred
def maps(m,x,cnn):
    store=[]
    if cnn:
        def capture(_,args,out):store.append(out);out.retain_grad()
        hook=m.layer4.register_forward_hook(capture)
        z=m(scale(x));z.max(1).values.sum().backward()
        a=store[0];heat=(a*a.grad.mean((2,3),keepdim=True)).sum(1).relu()
    else:
        att=m.blocks[-1].attn;att.fused_attn=False
        hook=att.attn_drop.register_forward_hook(lambda _,a,out:store.append(out.detach()))
        with torch.no_grad():m(scale(x))
        heat=store[0].mean(1)[:,0,1:].reshape(-1,14,14)
    hook.remove()
    return F.interpolate(heat[:,None],(224,224),mode='bilinear')[:,0].detach().cpu()
def main():
    info('q1');x,y,names=data('train');v,t,ids=data('val')
    rng=np.random.default_rng(SEED)
    small=tensor(np.concatenate([rng.choice(idx,round(len(idx)*.2),False) for a in range(10) if len(idx:=np.flatnonzero(y.cpu().numpy()==a))]))
    write('q1_split',dict(small=[names[i] for i in small.tolist()],full=len(y),validation=len(t)))
    logs={};results={};preds=[]
    for arch in ['R18','DeiT']:
        for frac in [20,100]:
            idx=small if frac==20 else torch.arange(len(y),device=DEV)
            for pre in [False,True]:
                seed();name=f'{arch}-{frac}-'+('FT' if pre else 'RI')
                m=net(arch,pre)
                stat=measure(m,lambda:m(scale(v[:1])))
                stat['batch']=min(32,len(v));stat['batch_ms']=measure(m,lambda:m(scale(v[:32])),False)['ms']
                epochs=1 if SMOKE else 12
                opt=torch.optim.AdamW(m.parameters(),lr=5e-5 if pre else 5e-4,weight_decay=.02)
                sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
                logs[name]=[]
                for ep in range(epochs):
                    m.train();loss=acc=0
                    for j in batches(len(idx),128):
                        k=idx[j];opt.zero_grad(set_to_none=True)
                        with amp():
                            z=m(flip(scale(x[k])));l=F.cross_entropy(z,y[k])
                        l.backward();opt.step()
                        loss+=len(j)*l.item();acc+=(z.argmax(1)==y[k]).sum().item()
                    sch.step();va,vl,pred=evaluate(m,v,t)
                    row=dict(train_loss=loss/len(idx),val_loss=vl,train_acc=acc/len(idx),val_acc=va)
                    logs[name].append(row);print(name,ep+1,row,flush=True);write('q1_history',logs)
                stat.update(top1=va)
                for p,col in [(.1,'mask10'),(.3,'mask30'),(4,'shuffle4')]:
                    stat[col]=evaluate(m,v,t,p)[0]
                results[name]=stat;write('q1_scores',results)
                torch.save(m.state_dict(),W/(name+'.pt'))
                if frac==100 and pre:preds.append(pred.cpu().numpy())
                del opt,sch,m,z,l
    for key in ['train_loss','val_loss','val_acc']:curve('q1_'+key,logs,key)
    ok=np.array(preds)==t.cpu().numpy()
    ix=np.concatenate([np.flatnonzero(mask)[:2] for mask in [ok.all(0),ok[0]!=ok[1],~ok.any(0)]])
    if len(ix)==0:ix=np.arange(3)
    fig,axs=plt.subplots(len(ix),3,figsize=(7,len(ix)*2.3),squeeze=False)
    for col in range(3):
        if col:
            a=['R18','DeiT'][col-1];m=net(a,False)
            m.load_state_dict(torch.load(W/(a+'-100-FT.pt'),map_location=DEV,weights_only=True));m.eval()
            heat=maps(m,v[ix],col==1)
        for r,i in enumerate(ix):
            ax=axs[r,col];ax.imshow(v[i].permute(1,2,0).cpu());ax.axis('off')
            if col:ax.imshow(heat[r],alpha=.48,cmap='inferno')
            ax.set_title('Truth '+str(t[i].item()) if not col else a+' '+str(preds[col-1][i]),fontsize=9)
    savefig('q1_focus');write('q1_cases',[dict(file=ids[i],truth=int(t[i]),cnn=int(preds[0][i]),vit=int(preds[1][i])) for i in ix])
if __name__=='__main__':main()

