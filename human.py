"""Same single-person COCO split for binary segmentation and 17-joint pose."""
from common import *
from subsets import path,read
from pycocotools import mask as cm
from transformers import SegformerConfig,SegformerForSemanticSegmentation,SamModel,SamProcessor
from concurrent.futures import ThreadPoolExecutor
from detect import model,pack,predict
S=192
pairs=[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]
def load(split):
    ids=json.loads((D/'splits.json').read_text())[split]
    if SMOKE:
        split='train'
        allids=json.loads((D/'splits.json').read_text())['train']
        avail=[i for i in allids if path('train',i).exists()]
        ids=avail[:8] if len(ids)>500 else avail[8:10]
    wanted=set(ids)
    ann={a['image_id']:a for a in read('person_keypoints',split)['annotations'] if a['image_id'] in wanted}
    def process(i):
        a=ann[i];im=image(path(split,i));h,w=im.shape[:2]
        mask=cm.decode(cm.merge(cm.frPyObjects(a['segmentation'],h,w)))
        k=np.array(a['keypoints'],dtype='float32').reshape(17,3)
        x,y,bw,bh=a['bbox']
        x0,y0=max(0,int(x-.1*bw)),max(0,int(y-.1*bh))
        x1,y1=min(w,int(np.ceil(x+1.1*bw))),min(h,int(np.ceil(y+1.1*bh)))
        k[:,:2]=(k[:,:2]-[x0,y0])/[x1-x0,y1-y0]
        return cv2.resize(im,(S,S)),cv2.resize(mask,(S,S),interpolation=cv2.INTER_NEAREST),cv2.resize(im[y0:y1,x0:x1],(S,S)),k
    with ThreadPoolExecutor(6) as pool:
        a,b,c,d=[tensor(np.stack(v)) for v in zip(*pool.map(process,ids))]
    return a.permute(0,3,1,2),b.float(),c.permute(0,3,1,2),d,ids
def block(a,b,r=1):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=r,dilation=r,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class UNet(nn.Module):
    def __init__(self,r):
        super().__init__()
        self.down=nn.ModuleList([block(3,16),block(16,32),block(32,64)])
        self.mid=block(64,128,r)
        self.up=nn.ModuleList([block(192,64),block(96,32),block(48,16)])
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        skips=[]
        for b in self.down:x=b(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.mid(x)
        for b,skip in zip(self.up,skips[::-1]):x=b(torch.cat((F.interpolate(x,scale_factor=2),skip),1))
        return self.out(x)[:,0]
class Seg(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=SegformerForSemanticSegmentation(SegformerConfig(num_labels=1,hidden_sizes=[32,64,160,256],depths=[2]*4,decoder_hidden_size=256))
    def forward(self,x):
        return F.interpolate(self.net(pixel_values=x).logits,(S,S),mode='bilinear',align_corners=False)[:,0]
class Pose(nn.Module):
    def __init__(self,coord):
        super().__init__();self.coord=coord
        self.body=nn.Sequential(block(3,24),nn.MaxPool2d(2),block(24,48),nn.MaxPool2d(2),block(48,96),nn.MaxPool2d(2),block(96,128))
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(2048,256),nn.ReLU(),nn.Linear(256,34),nn.Sigmoid()) if coord else nn.Sequential(nn.ConvTranspose2d(128,64,4,2,1),nn.BatchNorm2d(64),nn.ReLU(),nn.Conv2d(64,17,1))
    def forward(self,x):
        z=self.head(self.body(x))
        return z.reshape(-1,17,2) if self.coord else z
def loss_pose(z,k,coord):
    tgt=k[:,:,:2];valid=(k[:,:,2]>0).float()
    if coord:loss=F.smooth_l1_loss(z,tgt,beta=.05,reduction='none').mean(-1)
    else:
        a=torch.arange(48,device=DEV)+.5
        dx=a-tgt[...,0,None]*48;dy=a-tgt[...,1,None]*48
        h=torch.exp(-(dx.square()[...,None,:]+dy.square()[...,None])/(2*1.6**2))
        loss=((z-h).square()*(1+8*h)).mean((2,3))
    return (loss*valid).sum()/valid.sum().clamp_min(1)
def pose_metrics(z,k):
    if z.ndim==4:
        a=z.flatten(2).argmax(-1);z=(torch.stack([a%48,a//48],-1)+.5)/48
    dist=(z-k[:,:,:2]).norm(dim=2);valid=k[:,:,2]>0
    ret={}
    for name,group in [('all',list(range(17))),('head',list(range(5))),('wrist',[9,10]),('ankle',[15,16])]:
        d=dist[:,group][valid[:,group]]
        for t in [.05,.1]:ret[name+str(t)]=(d<=t).float().mean().item() if len(d) else None
    return ret,z
def seg_metrics(z,y):
    p=z.bool();gt=y.bool()
    n=lambda a:a.float().sum((1,2))
    smooth=1e-7
    iou=lambda a,b:(n(a&b)+smooth)/(n(a|b)+smooth)
    boundary=lambda a:a & (F.max_pool2d((~a).float(),3,1,1)>0)
    near=lambda a:F.max_pool2d(a.float(),5,1,2)>0
    a,b=boundary(p),boundary(gt)
    pr=n(a&near(b))/n(a).clamp_min(1);rec=n(b&near(a))/n(b).clamp_min(1)
    return dict(mIoU=((iou(p,gt)+iou(~p,~gt))/2).mean().item(),Dice=((2*n(p & gt)+smooth)/(n(p)+n(gt)+smooth)).mean().item(),BF1=(2*pr*rec/(pr+rec+smooth)).mean().item())
def train(name,m,tr,va,seg,flip_aug=False,epochs=None,train_seed=SEED,dest=W):
    seed(train_seed);m=m.to(DEV);x,y=tr;v,t=va
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    epochs=1 if SMOKE else (epochs or (22 if seg else 35))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs);hist=[]
    for ep in range(epochs):
        m.train();total=0
        for j in batches(len(x),32):
            a=scale(x[j]);b=y[j].clone()
            if seg or flip_aug:
                f=torch.rand(len(j),device=DEV)<.5;a[f]=a[f].flip(-1)
                if seg:b[f]=b[f].flip(-1)
                else:b[f]=b[f][:,pairs];b[f,:,0]=1-b[f,:,0]
            opt.zero_grad(set_to_none=True)
            with amp():
                z=m(a)
                if seg:
                    p=z.float().sigmoid()
                    loss=F.binary_cross_entropy_with_logits(z,b)+1-(2*(p*b).sum()+1)/(p.sum()+b.sum()+1)
                else:loss=loss_pose(z,b,m.coord)
            loss.backward();opt.step();total+=len(j)*loss.item()
        sched.step();m.eval()
        with torch.no_grad():
            pred=torch.cat([m(scale(z)) for z in v.split(32)])
            if seg:out=seg_metrics(pred>0,t);viz=pred>0
            else:out,viz=pose_metrics(pred,t)
        hist.append(dict(loss=total/len(x),**out));print(name,ep+1,hist[-1])
    torch.save(m.state_dict(),dest/(name+'.pt'))
    sample=scale(v[:1]).contiguous()
    out.update(measure(m,lambda:m(sample)))
    if name=='HeatFlip' and DEV=='cuda':
        m.half();sample=sample.half()
        with torch.no_grad():z=torch.cat([m(scale(q).half()) for q in v.split(32)])
        fp,_=pose_metrics(z.float(),t);fp.update(measure(m,lambda:m(sample)))
        out['FP16']=fp;out['speedup']=out['ms']/fp['ms']
    return out,hist,viz[:3].cpu()
@torch.no_grad()
def sam_eval(v,t):
    from PIL import Image
    sam=SamModel.from_pretrained(str(D/'sam'),local_files_only=True).to(DEV).eval()
    proc=SamProcessor.from_pretrained(str(D/'sam'),local_files_only=True)
    det,_=model('FRCNN');names=['One','Multi','Box'];timing={k:[] for k in names};pred={k:[] for k in names}
    misses=0
    for i,(rgb,mask) in enumerate(zip(v,t)):
        im=rgb.permute(1,2,0).contiguous().cpu().numpy()
        y=mask.cpu().numpy().astype('uint8')
        def point(z):return list(cv2.minMaxLoc(cv2.distanceTransform(z,cv2.DIST_L2,5))[3])
        pos=point(y);yy=y.copy();cv2.circle(yy,tuple(pos),10,0,-1)
        other=point(yy) if yy.any() else pos
        neg=point(1-y)
        sync();start=time.perf_counter()
        d,_=predict(det,None,pack(im,None),(S,S));p=d['boxes'][(d['labels']==1)&(d['scores']>=.3)]
        box=p[0].tolist() if len(p) else None
        sync();dt=(time.perf_counter()-start)*1000
        for name in names:
            if name=='Box' and box is None:
                misses+=1;pred[name].append(torch.zeros_like(mask,dtype=torch.bool));timing[name].append(dt);continue
            opts={'input_boxes':[[box]]} if name=='Box' else {'input_points':[[pos]] if name=='One' else [[pos,other,neg]],'input_labels':[[1]] if name=='One' else [[1,1,0]]}
            sync();start=time.perf_counter()
            inp=proc(images=Image.fromarray(im),return_tensors='pt',**opts).to(DEV)
            z=sam(**inp,multimask_output=True)
            index=z.iou_scores[0,0].argmax()
            res=proc.image_processor.post_process_masks(z.pred_masks,inp['original_sizes'],inp['reshaped_input_sizes'])[0][0,index]
            pred[name].append(res.to(DEV));sync()
            timing[name].append((time.perf_counter()-start)*1000+(dt if name=='Box' else 0))
        if i%25==0:print('SAM',i,len(t))
    results={};examples={}
    for name in names:
        z=torch.stack(pred[name]);results[name]=dict(**seg_metrics(z,t),ms=float(np.median(timing[name])))
        examples[name]=z[:3].cpu()
    results['Box']['misses']=misses
    return results,examples
def main():
    info('q4')
    x,y,c,k,tr=load('train');v,t,d,h,va=load('val')
    write('q4_split',dict(train=tr,val=va))
    hist={};table={};masks={'GT':t[:3].cpu()};joints={'GT':h[:3,:,:2].cpu()}
    for name,ctor,seg in [('U1',lambda:UNet(1),True),('U2',lambda:UNet(2),True),('SegFormer',Seg,True),('Coord',lambda:Pose(True),False),('Heat',lambda:Pose(False),False),('HeatFlip',lambda:Pose(False),False)]:
        seed()
        table[name],hist[name],viz=train(name,ctor(),(x,y) if seg else (c,k),(v,t) if seg else (d,h),seg,name=='HeatFlip')
        (masks if seg else joints)[name]=viz
        write('q4_scores',table);write('q4_history',hist)
    for key in ['Dice','all0.1']:curve('q4_'+key,{n:r for n,r in hist.items() if key in r[0]},key)
    res,ex=sam_eval(v,t);masks.update(ex);table.update(res);write('q4_scores',table)
    for tag,cols,images in [('seg',masks,v),('pose',joints,d)]:
        rows=min(len(v),3);fig,ax=plt.subplots(rows,len(cols),figsize=(2.2*len(cols),rows*2.4),squeeze=False)
        for j,(key,p) in enumerate(cols.items()):
            for i in range(rows):
                a=ax[i,j];a.imshow(images[i].permute(1,2,0).cpu());a.axis('off')
                if tag=='seg':a.imshow(np.ma.masked_equal(p[i].numpy(),0),cmap='autumn',alpha=.55,vmin=0,vmax=1)
                else:
                    pts=p[i][h[i,:,2].cpu()>0]*S;a.scatter(pts[:,0],pts[:,1],s=10,c='yellow',edgecolors='k',lw=.4)
                    a.set_xlim(0,S);a.set_ylim(S,0)
                if not i:a.set_title(key)
        savefig('q4_'+tag)
if __name__=='__main__':main()

