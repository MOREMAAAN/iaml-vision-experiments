"""Verify duration runs. Summaries require all matched runs, never smoke data."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean,stdev

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def verify(root,weights=False,base=None):
    plan=load(root/'plan.json')
    if plan['smoke'] or load(root/'duration_env.json')['smoke']:
        raise ValueError("Smoke outputs are not formal evidence")
    if len(set(plan['seeds']))!=3 or len(plan['seeds'])!=3:
        raise ValueError('Expected three distinct seeds')
    if base:
        for i in plan['epochs']:
            file=f'q{i}_split.json'
            if load(root/file)!=load(base/file):
                raise ValueError('Mismatched sample IDs: '+file)
        import numpy as np
        if not np.array_equal(np.load(root/'q2_unlabeled.npy'),np.load(base/'q2_unlabeled.npy')):
            raise ValueError('Mismatched unlabeled IDs')
    records={}
    missing=[]
    for q,cases in plan['epochs'].items():
        for name,lo,hi in cases:
            for s in plan['seeds']:
                for n in (lo,hi):
                    file=root/f'q{q}_{name}_{s}_{n}.json'
                    if not file.exists():
                        missing.append(file.name)
                        continue
                    row=load(file)
                    if row['smoke'] or (row['group'],row['name'],row['seed'],row['epochs'])!=(q,name,s,n):
                        raise ValueError('Unexpected record: '+file.name)
                    if len(row['history'])!=n or row['seconds']<=0:
                        raise ValueError('Truncated history: '+file.name)
                    for ep in ([n] if n==lo else [n//2,n]):
                        if not all(math.isfinite(x) for x in row['scores'][str(ep)].values() if x is not None):
                            raise ValueError('Invalid score: '+file.name)
                    if weights:
                        p=root/'weights'/str(s)/str(n)/(name+'.pt')
                        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['weight_sha256']:
                            raise ValueError('Weight check failed: '+str(p))
                    records[name,s,n]=row
    if missing:
        raise RuntimeError(f'{len(missing)} runs missing. First missing file: {missing[0]}')
    return plan,records

def summarize(plan,records):
    seeds=plan['seeds']
    for q,cases in plan['epochs'].items():
        for name,lo,hi in cases:
            def values(n,ep,key):
                return [100*records[name,s,n]['scores'][str(ep)][key] for s in seeds]
            for key in records[name,seeds[0],lo]['scores'][str(lo)]:
                if key=='loss':continue
                a=values(lo,lo,key);b=values(hi,hi//2,key);c=values(hi,hi,key)
                d=[v-u for u,v in zip(a,c)];e=[v-u for u,v in zip(b,c)]
                yield dict(question=q,model=name,metric=key,short_epochs=lo,long_epochs=hi,
                           short_mean=mean(a),short_sd=stdev(a),mid_mean=mean(b),mid_sd=stdev(b),
                           long_mean=mean(c),long_sd=stdev(c),delta_pp=mean(d),delta_sd=stdev(d),
                           gain_after_mid_pp=mean(e),paired_improvements=sum(x>0 for x in d),
                           **{f'delta_{s}':v for s,v in zip(seeds,d)})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    data=Path(os.environ.get('IAML_DATA',Path(__file__).resolve().parents[1]/'data'))
    p.add_argument('--root',type=Path,default=Path(os.environ.get('IAML_STUDY',data.parent/'duration')))
    p.add_argument('--base',type=Path,help='Original results directory for split comparison')
    p.add_argument('--weights',action='store_true')
    opt=p.parse_args()
    plan,records=verify(opt.root,opt.weights,opt.base)
    rows=list(summarize(plan,records))
    target=opt.root/'comparison.csv'
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(len(records),'training runs,',len(rows),'metric rows,',round(sum(x['seconds'] for x in records.values())/60,1),'training minutes')
    print(target)

