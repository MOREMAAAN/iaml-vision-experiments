"""Post-hoc paired analysis of the held-out tennis scenes, using existing weights."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import json, hashlib, platform
from importlib.metadata import version
import numpy as np
import torch
from common import D, W, OUT, SEED, write, image
from detect import COCO, COCOeval, path, model, predict, pack, box_convert
import matplotlib.pyplot as plt

def metrics(gt, ids, net):
    pred=[]
    for i in ids:
        x=image(path("train",i))
        out,_=predict(net,None,pack(x,None),x.shape[:2])
        boxes=box_convert(out["boxes"],"xyxy","xywh").tolist()
        for box,s,k in zip(boxes,out["scores"].tolist(),out["labels"].tolist()):
            if k in gt.cats:
                pred.append(dict(image_id=i,category_id=k,bbox=box,score=s))
    ev=COCOeval(gt,gt.loadRes(pred),"bbox")
    ev.params.imgIds=ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev

def extract(ev,label):
    k=ev.params.catIds.index(ev.cocoGt.getCatIds(catNms=[label])[0])
    n=len(ev.params.imgIds)
    offset=k*n*len(ev.params.areaRng)
    group=ev.evalImgs[offset:offset+n]  # all object sizes
    ref=ev.eval["precision"][:,:,k,0,-1].mean(1)
    if min(ref)<0:
        raise ValueError("No ground truth for "+label)
    return group,ref

def sample_ap(group,draw,recall):
    # Duplicate the entire image record for each draw. Matches are image-local.
    batch=[group[j] for j in draw if group[j] is not None]
    count=sum(np.count_nonzero(e["gtIgnore"]==0) for e in batch)
    if not count:
        raise ValueError("Sample without positives")
    order=np.argsort(-np.concatenate([e["dtScores"] for e in batch]),kind="stable")
    hit=np.concatenate([e["dtMatches"] for e in batch],axis=1)[:,order]>0
    keep=~np.concatenate([e["dtIgnore"] for e in batch],axis=1)[:,order]
    tp=(hit & keep).cumsum(1)
    precision=tp/(keep.cumsum(1)+np.spacing(1))
    envelope=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
    envelope=np.pad(envelope,((0,0),(0,1)))
    curve=np.array([p[np.searchsorted(t/count,recall)] for p,t in zip(envelope,tp)])
    return curve.mean(1)

def inspect_car(gt,ids,before,after):
    # Exploratory check of the largest class contribution to the AP75 change.
    cid=gt.getCatIds(catNms=["car"])[0]
    ann=gt.loadAnns(gt.getAnnIds(imgIds=ids,catIds=[cid],iscrowd=False))
    if len(ann)!=1:
        return {}
    i=ann[0]["image_id"]
    rgb=image(path("train",i))
    x,y,w,h=ann[0]["bbox"]
    fig,axes=plt.subplots(1,3,figsize=(9,2.75))
    data=dict(image_id=i,gt_xywh=[x,y,w,h])
    def rect(ax,box,c,ls):
        a,b,u,v=box
        ax.add_patch(plt.Rectangle((a,b),u,v,fill=False,color=c,lw=1.6,ls=ls))
    axes[0].imshow(rgb)
    rect(axes[0],data["gt_xywh"],"#fff500","-")
    axes[0].set_title(f"COCO train / {i}",fontsize=10)
    axes[0].axis("off")
    for ax,ev,label in zip(axes[1:],[before,after],["Before","After"]):
        preds=sorted(ev.cocoDt.imgToAnns[i],key=lambda a:-a["score"])
        car=[d for d in preds if d["category_id"]==cid]
        ax.imshow(rgb)
        rect(ax,data["gt_xywh"],"#fff500","--")
        title=label+" / no car"
        if car:
            d=car[0]
            iou=float(ev.ious[i,cid][0,0])
            rect(ax,d["bbox"],"#00ffff","-")
            data[label]=dict(xywh=d["bbox"],score=d["score"],iou=iou)
            title=label+f" / IoU {iou:.3f}"
        ax.set_xlim(max(0,x-.45*w),min(rgb.shape[1],x+1.45*w))
        ax.set_ylim(min(rgb.shape[0],y+h+.55*w),max(0,y-.55*w))
        ax.set_title(title,fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT/"tennis_car.png",dpi=260,bbox_inches="tight")
    plt.close(fig)
    return data

def main():
    torch.set_num_threads(4)
    splits=json.loads((D/"splits.json").read_text())
    ids=sorted(splits["tennis_test"])
    assert len(set(ids))==len(ids)==40 and not set(ids)&set(splits["tennis_train"])
    gt=COCO(str(D/"annotations/instances_train2017.json"))
    net,_=model("FRCNN")
    checkpoint=W/"tennis.pt"
    before=metrics(gt,ids,net)
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    after=metrics(gt,ids,net.eval())
    summary=dict(images=ids,seed=SEED,repeats=5000,
        python=platform.python_version(),device="cpu",torch=str(torch.__version__),
        torchvision=version("torchvision"),pycocotools=version("pycocotools"),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        all_ap=[float(m.stats[0]) for m in [before,after]])
    summary["categories"]={}
    for k,cid in enumerate(before.params.catIds):
        label=gt.cats[cid]["name"]
        precision=before.eval["precision"][:,:,k,0,-1]
        if (precision<0).all():
            continue
        group,v0=extract(before,label)
        _,v1=extract(after,label)
        counts=[np.count_nonzero(g["gtIgnore"]==0) if g is not None else 0 for g in group]
        summary["categories"][label]=dict(instances=sum(counts),images=np.count_nonzero(counts),
            ap=[v0.mean(),v1.mean()],ap75=[v0[5],v1[5]])
    for key,ix in [("ap",0),("ap75",2)]:
        np.testing.assert_allclose(np.mean([r[key] for r in summary["categories"].values()],axis=0),
            [m.stats[ix] for m in [before,after]],atol=1e-12,rtol=0)
    summary["car_case"]=inspect_car(gt,ids,before,after)
    resamples=np.random.default_rng(SEED).integers(0,len(ids),(summary["repeats"],len(ids)))
    fig,axes=plt.subplots(1,2,figsize=(8,2.8),sharey=True)
    arrays={}
    for ax,label in zip(axes,["tennis racket","person"]):
        raw=[];samples=[]
        for ev in (before,after):
            group,ref=extract(ev,label)
            calc=lambda draw:sample_ap(group,draw,ev.params.recThrs)
            np.testing.assert_allclose(calc(range(len(ids))),ref,atol=1e-12,rtol=0)
            raw.append([float(ref.mean()),float(ref[0]),float(ref[5])])
            samples.append(np.array([calc(draw) for draw in resamples]))
        delta=(samples[1]-samples[0]).mean(1)*100
        point=100*(raw[1][0]-raw[0][0])
        arrays[label.replace(" ","_")]=delta
        lo,hi=np.percentile(delta,[2.5,97.5])
        counts=[np.count_nonzero(g["gtIgnore"]==0) if g is not None else 0 for g in group]
        summary[label]=dict(before=raw[0],after=raw[1],instances=sum(counts),images=np.count_nonzero(counts),
                            delta_pp=point,percentile95_pp=[lo,hi])
        print(label,summary[label],flush=True)
        ax.hist(delta,bins=36,color=".75",edgecolor="white",linewidth=.45)
        ax.axvline(0,c=".25",ls="--",lw=1)
        ax.axvline(point,c="k",lw=1.3)
        ax.set_title(label.capitalize()+f"   [{lo:+.2f}, {hi:+.2f}]")
        ax.set_xlabel("AP change (percentage points)")
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Resamples")
    fig.tight_layout()
    fig.savefig(OUT/"tennis_bootstrap.png",dpi=280,bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(OUT/"tennis_bootstrap.npz",**arrays)
    write("tennis_audit",summary)

if __name__=="__main__":
    main()

