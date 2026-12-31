"""Deterministic COCO splits. No use of val2017 for training."""
import json,random,sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fetch import D,S3,get
from PIL import Image
SEED=20261231
def read(kind,split):
    return json.loads((D/f'annotations/{kind}_{split}2017.json').read_bytes())
def choose(split,n):
    obj=read('person_keypoints',split)
    image={im['id']:im for im in obj['images']}
    people=defaultdict(list)
    for a in obj['annotations']:people[a['image_id']].append(a)
    eligible=[]
    for k,persons in people.items():
        a=persons[0];im=image[k]
        if (len(persons)==1 and not a['iscrowd'] and a['num_keypoints']>=8 and a['segmentation']
            and a['area']>=.05*im['width']*im['height']):
            eligible.append(k)
    print(split,len(eligible),flush=True)
    ids=random.Random(SEED).sample(sorted(eligible),min(n,len(eligible)))
    return ids
def make():
    tr=choose('train',2000);va=choose('val',500)
    det=read('instances','train')
    pool=sorted({a['image_id'] for a in det['annotations'] if a['category_id']==43 and not a['iscrowd']}-set(tr))
    # COCO category 43 = tennis racket
    assert next(c['name'] for c in det['categories'] if c['id']==43)=='tennis racket'
    sport=random.Random(SEED).sample(pool,200)
    splits=dict(train=tr,val=va,tennis_train=sport[:160],tennis_test=sport[160:])
    (D/'splits.json').write_text(json.dumps(splits))
    print({k:len(v) for k,v in splits.items()},flush=True)
    return splits
def path(split,i):return D/f'{split}2017/{i:012d}.jpg'
def one(i):
    file=path('train',i)
    try:
        get(S3+'train2017/'+file.name,file)
        with Image.open(file) as im:im.verify()
    except Exception as e:print('failed',i,e,flush=True);return i
def download(s):
    ids=s['tennis_train']+s['tennis_test']+s['train']
    with ThreadPoolExecutor(12) as pool:
        failed=[v for v in pool.map(one,ids) if v]
    if failed:raise RuntimeError(failed)
if __name__=='__main__':
    s=make()
    if '--index-only' not in sys.argv:download(s)

