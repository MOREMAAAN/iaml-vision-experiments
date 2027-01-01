"""CPU-only checks of fixed models. Run after training and paired.py."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
from human import load, Pose, UNet, Seg
from common import D, W, OUT, scale, torch, np, write, image, plt
from human import pose_metrics, seg_metrics
from detect import COCO, model, predict, pack, path, targets, errors, box_iou
from matplotlib.patches import Rectangle
from subsets import read
from collections import Counter
import json


def robustness():
    data = np.load(OUT/'q1_pred.npz')
    flags = {a:(data[a] == data['truth']).astype(int) for a in ['R18','DeiT']}
    n = len(data['truth'])
    rows = []
    rng = np.random.default_rng(20261231)
    for j in (1, 2, 3):
        loss = {a:v[0]-v[j] for a,v in flags.items()}
        delta = loss['R18'] - loss['DeiT']
        boot = np.concatenate([delta[rng.integers(n,size=(200,n))].mean(1) for _ in range(25)])
        rows.append(dict(n=n, lost={a:int(y.sum()) for a,y in loss.items()},
                         difference=int(delta.sum()),ci=np.quantile(boot,[.025,.975]).tolist()))
    return rows


@torch.inference_mode()
def full_labels():
    x,y,crop,key,ids = load('val')
    idx = (key[:,:,2]>0).all(1)
    result = {}
    for split in ('train','val'):
        wanted = set(json.loads((OUT/'q4_split.json').read_text())[split])
        if split=='val':
            assert set(ids)==wanted
        rows = [o for o in read('person_keypoints',split)['annotations'] if o['image_id'] in wanted]
        masks = {o['id']:o for o in read('instances',split)['annotations']
                 if o['category_id']==1 and o['image_id'] in wanted}
        assert len(rows)==len(masks)==len(wanted)
        assert all(len(o['keypoints'])==51 and o['num_keypoints']>=8 and
                   masks[o['id']]['image_id']==o['image_id'] and
                   masks[o['id']]['segmentation']==o['segmentation'] for o in rows)
        result[split] = dict(total=len(rows),full=sum(o['num_keypoints']==17 for o in rows),
                             counts=dict(Counter(v for o in rows for v in o['keypoints'][2::3])))
    assert int(idx.sum())==result['val']['full']
    full_hits={}
    for name,factory in [('Coord',lambda:Pose(True)),('Heat',lambda:Pose(False)),
                        ('HeatFlip',lambda:Pose(False)),('U1',lambda:UNet(1)),
                        ('U2',lambda:UNet(2)),('SegFormer',Seg)]:
        net=factory().eval()
        net.load_state_dict(torch.load(W/(name+'.pt'),map_location='cpu',weights_only=True))
        seg=name in ('U1','U2','SegFormer')
        pred=torch.cat([net(scale(b)) for b in (x if seg else crop).split(16)])
        if name in ('Coord','HeatFlip'):
            _,xy=pose_metrics(pred[idx],key[idx])
            distance=(xy-key[idx,:,:2]).norm(dim=-1)
            full_hits[name]=np.stack([(distance<=t).sum(1).numpy() for t in (.05,.1)])
        result[name]={}
        for label,mask in [('all',torch.ones_like(idx)),('full',idx),('partial',~idx)]:
            result[name][label]=(seg_metrics(pred[mask]>0,y[mask]) if seg
                                 else pose_metrics(pred[mask],key[mask])[0])
        print(name,result[name]['full'],flush=True)
    # Resample people, retaining all joints and both models for each draw.
    n=result['val']['full']
    rng=np.random.default_rng(20261231)
    draws=rng.integers(n,size=(5000,n))
    delta=full_hits['HeatFlip']-full_hits['Coord']
    result['paired']={'people':n,'change_hits':delta.sum(1).tolist(),
                      'ci':np.quantile(delta[:,draws].mean(2)/17,[.025,.975],axis=1).T.tolist()}
    return result


@torch.inference_mode()
def scene_check():
    gt=COCO(str(D/'annotations/instances_val2017.json'))
    rows,panels={},{}
    for name in ('FRCNN','SSD','DETR'):
        m,proc=model(name)
        for i in [139,776,441247]:
            x=image(path('val',i))
            out,_=predict(m,proc,pack(x,proc),x.shape[:2])
            b,l=targets(gt,i)
            counts=errors(b,l,out,.3)
            cats=[gt.cats[k]['name'] for k in l.tolist()]
            seen=set()
            diagnostics=[]
            for j in out['scores'].argsort(descending=True).tolist():
                score=float(out['scores'][j])
                if score < .3:
                    continue
                box=out['boxes'][j]
                io=box_iou(box[None],b)[0]
                order=io.argsort(descending=True).tolist()
                label=int(out['labels'][j])
                hits=[k for k in order if io[k]>=.5 and label==int(l[k])]
                match=next((k for k in hits if k not in seen),None)
                if match is not None:
                    seen.add(match)
                    continue
                k=hits[0] if hits else order[0]
                v=float(io[k])
                tag='duplicate' if hits else ('class' if v>=.5 else 'localization' if v>=.1 else 'background')
                cat=gt.cats.get(label,dict(name='NA'))['name']
                diagnostics.append([tag,cat,round(score,3),cats[k],round(v,3)])
                if ((i==139 and name=='DETR' and cat=='bottle' and cats[k]=='vase' and tag=='class') or
                    (i==776 and name=='SSD' and cat=='teddy bear' and tag=='localization') or
                    (i==441247 and name=='DETR' and tag=='background')):
                    panels.setdefault(i,(x,b[k],box,tag,cat,v))
            assert Counter(a[0] for a in diagnostics)==Counter({k:counts[k] for k in
                   ('class','localization','duplicate','background')})
            rows[f'{i}_{name}']=dict(counts=counts,miss=[cat for j,cat in enumerate(cats) if j not in seen],
                                     examples=diagnostics)
    fig,axes=plt.subplots(1,3,figsize=(11.4,3.65))
    for ax,i in zip(axes,[139,776,441247]):
        x,target,pred,tag,cat,v=panels[i]
        ax.imshow(x)
        boxes=[pred] if tag=='background' else [pred,target]
        for box,color,style in zip(boxes,['#00ffff','#ffde37'],['solid','dashed']):
            left,top,right,bottom=box.tolist()
            ax.add_patch(Rectangle((left,top),right-left,bottom-top,fill=False,
                                   linewidth=2,edgecolor=color,linestyle=style))
        z=torch.stack(boxes)
        low,high=z[:,:2].amin(0),z[:,2:].amax(0)
        mid=(low+high)/2
        w=max(60,float((high-low).max())*1.36)
        for j,n in enumerate([x.shape[1],x.shape[0]]):
            s=min(w,n)
            a=max(0,min(n-s,float(mid[j])-s/2))
            if j: ax.set_ylim(a+s,a)
            else: ax.set_xlim(a,a+s)
        ax.axis('off')
        ax.set_title(f'{i}    {cat}    IoU {v:.3f}',fontsize=12)
    fig.tight_layout(pad=.2)
    fig.savefig(OUT/'case_detail.png',dpi=220,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
    return rows


if __name__=='__main__':
    torch.set_num_threads(4)
    write('robustness',robustness())
    write('scene_check',scene_check())
    write('full_labels',full_labels())

