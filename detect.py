"""COCO validation plus tennis-domain transfer. Inference uses native transforms."""
from common import *
from subsets import path,read
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou,box_convert
from collections import Counter
from PIL import Image
from transformers import DetrForObjectDetection,DetrImageProcessor
def model(name):
    if name=='DETR':
        net=DetrForObjectDetection.from_pretrained(str(D/'detr'),use_pretrained_backbone=False,local_files_only=True)
        proc=DetrImageProcessor.from_pretrained(str(D/'detr'),local_files_only=True)
        return net.to(DEV).eval(),proc
    f='fasterrcnn_mobilenet_v3_large_320_fpn' if name=='FRCNN' else 'ssdlite320_mobilenet_v3_large'
    m=getattr(tv.models.detection,f)(weights=None,weights_backbone=None)
    m.load_state_dict(torch.load(next(D.glob(f+'*.pth')),map_location='cpu',weights_only=True))
    if name=='SSD':m.detections_per_img=100
    return m.to(DEV).eval(),None
def pack(rgb,proc):
    if proc is None:return [tensor(rgb).permute(2,0,1).float()/255]
    return proc(images=rgb,return_tensors='pt').to(DEV)
@torch.no_grad()
def predict(net,proc,inp,shape):
    if proc is None:return net(inp)[0],None
    z=net(**inp)
    r=proc.post_process_object_detection(z,threshold=0,target_sizes=[shape])[0]
    return r,z.logits[0].softmax(-1)[:,:-1].max(-1).values.cpu().numpy()
def targets(gt,i):
    ann=[a for a in gt.imgToAnns[i] if not a['iscrowd'] and min(a['bbox'][2:])>0]
    boxes=box_convert(torch.tensor([a['bbox'] for a in ann],dtype=torch.float32).reshape(-1,4),'xywh','xyxy')
    return boxes,torch.tensor([a['category_id'] for a in ann],dtype=torch.long)
def overlap(boxes,labels):
    m=box_iou(boxes,boxes);m.fill_diagonal_(0)
    return ((m>=.3)&(labels[:,None]==labels)).any(1)
def errors(boxes,labels,out,threshold,dense=False):
    # Score-order one-to-one matches. Duplicate is a second correct-class hit.
    keep=out['scores']>=threshold
    iou=box_iou(out['boxes'][keep].cpu(),boxes)
    pred=out['labels'][keep].cpu();seen=set();c=Counter()
    mask=overlap(boxes,labels) if dense else torch.ones(len(labels),dtype=torch.bool)
    for j in out['scores'][keep].cpu().argsort(descending=True).tolist():
        order=iou[j].argsort(descending=True).tolist()
        hits=[k for k in order if iou[j,k]>=.5 and pred[j]==labels[k]]
        new=next((k for k in hits if k not in seen),None)
        if new is not None:
            seen.add(new)
            if mask[new]:c['tp']+=1
        elif hits:
            if mask[hits[0]]:c['duplicate']+=1
        elif not dense:
            mx=float(iou[j].max()) if order else 0.
            c['class' if mx>=.5 else 'localization' if mx>=.1 else 'background']+=1
    c['miss']+=int(mask.sum())-c['tp'];c['gt']+=int(mask.sum())
    return c
def evaluate(name,m,proc,gt,ids,split,examples=None):
    pred=[];queries=[];counts=Counter();sweep={};met={}
    for ix,i in enumerate(ids):
        rgb=image(path(split,i));shape=rgb.shape[:2];inp=pack(rgb,proc)
        boxes,labels=targets(gt,i)
        if ix==0:
            met=measure(m,lambda:predict(m,proc,inp,shape))
            met['FPS']=1000/met['ms'];met['benchmark_image']=i
        out,q=predict(m,proc,inp,shape)
        if q is not None:queries.append(q)
        b=box_convert(out['boxes'],'xyxy','xywh').cpu().tolist()
        for bb,s,k in zip(b,out['scores'].cpu().tolist(),out['labels'].cpu().tolist()):
            if k in gt.cats:pred.append(dict(image_id=i,category_id=k,bbox=bb,score=s))
        counts.update(errors(boxes,labels,out,.3))
        if name=='FRCNN' and (SMOKE or overlap(boxes,labels).any()):
            old=(m.roi_heads.nms_thresh,m.roi_heads.score_thresh)
            for nms in [.3,.5,.7]:
                m.roi_heads.nms_thresh=nms;m.roi_heads.score_thresh=.1
                o,_=predict(m,proc,inp,shape)
                for th in [.1,.3,.5]:sweep.setdefault(f'{nms}/{th}',Counter()).update(errors(boxes,labels,o,th,True))
            m.roi_heads.nms_thresh,m.roi_heads.score_thresh=old
        if examples is not None and i in examples:
            canvas=rgb.copy()
            for bb,s,k in zip(out['boxes'].cpu().numpy(),out['scores'].cpu().numpy(),out['labels'].cpu().numpy()):
                if s<.3 or int(k) not in gt.cats:continue
                x,y,r,d=map(int,bb)
                cv2.rectangle(canvas,(x,y),(r,d),(255,185,10),2)
                cv2.putText(canvas,gt.cats[int(k)]['name'],(x,max(12,y)),0,.45,(30,30,245),2)
            examples[i][name]=canvas
        if ix%250==0:print(name,ix,len(ids),flush=True)
    if queries:
        q=np.array(queries);np.save(OUT/'q3_queries.npy',q)
        fig,ax=plt.subplots(1,2,figsize=(8,3));ax[0].hist(q.flatten(),30,color='.35');ax[0].set_yscale('log')
        ax[0].set_xlabel('Max foreground probability');ax[1].bar(range(q.shape[1]),(q>.5).mean(0),color='.25')
        ax[1].set_xlabel('Query index');ax[1].set_ylabel('Fraction above 0.5');savefig('q3_queries')
    if sweep:write('q3_threshold',sweep)
    if not pred:raise RuntimeError('No detections')
    ev=COCOeval(gt,gt.loadRes(pred),'bbox');ev.params.imgIds=ids
    ev.evaluate();ev.accumulate();ev.summarize()
    met.update(dict(zip(['AP','AP50','AP75','APS','APM','APL'],ev.stats[:6])))
    met['error']=dict(counts)
    return met
def main():
    info('q3')
    sample=json.loads((D/'splits.json').read_text())
    source='train' if SMOKE else 'val'
    gt=COCO(str(D/f'annotations/instances_{source}2017.json'))
    ids=sample['tennis_test'][:3] if SMOKE else sorted(gt.imgs)
    if SMOKE:cases=ids
    else:
        cases=[next(i for i in ids if any(0<a['area']<1024 and not a['iscrowd'] for a in gt.imgToAnns[i]))]
        cases.append(next(i for i in ids if i not in cases and overlap(*targets(gt,i)).any()))
        cases.append(max((i for i in ids if i not in cases),key=lambda i:len(set(a['category_id'] for a in gt.imgToAnns[i]))))
    examples={i:{} for i in cases};write('q3_cases',cases);table={}
    for name in ['FRCNN','SSD','DETR']:
        m,p=model(name)
        table[name]=evaluate(name,m,p,gt,ids,source,examples);write('q3_scores',table)
        del m,p
        if DEV=='cuda':torch.cuda.empty_cache()
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    for row,i in enumerate(cases):
        for col,name in enumerate(['FRCNN','SSD','DETR']):
            ax=axes[row,col];ax.imshow(examples[i][name]);ax.set_title(f'{name} / {i}');ax.axis('off')
    savefig('q3_examples')
    del gt
    gt=COCO(str(D/'annotations/instances_train2017.json'))
    m,p=model('FRCNN')
    tr=sample['tennis_train'];te=sample['tennis_test']
    if SMOKE:tr=tr[:2];te=te[:2]
    table['before']=evaluate('before',m,p,gt,te,'train')
    for par in m.backbone.parameters():par.requires_grad_(False)
    opt=torch.optim.SGD([v for v in m.parameters() if v.requires_grad],lr=.001,momentum=.9,weight_decay=.0001)
    hist=[]
    for ep in range(1 if SMOKE else 6):
        random.shuffle(tr);total=0;m.train();m.backbone.eval()
        for a in range(0,len(tr),4):
            inputs=[];target=[]
            for i in tr[a:a+4]:
                b,l=targets(gt,i);target.append(dict(boxes=b.to(DEV),labels=l.to(DEV)))
                inputs+=pack(image(path('train',i)),None)
            loss=sum(m(inputs,target).values());opt.zero_grad();loss.backward();opt.step()
            total+=loss.item()*len(inputs)
        hist.append(dict(loss=total/len(tr)));print(ep,hist[-1])
    torch.save(m.state_dict(),W/'tennis.pt')
    table['after']=evaluate('after',m.eval(),p,gt,te,'train')
    write('q3_scores',table);write('q3_history',hist);curve('q3_loss',{'FRCNN':hist},'loss')
if __name__=='__main__':main()

