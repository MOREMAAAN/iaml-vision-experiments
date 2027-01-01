"""Recompute all duration statistics from the small, published numeric records."""
import argparse
import csv
import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import verify, summarize

HERE = Path(__file__).resolve().parent

def displayed(value):
    return Decimal(str(round(value,10))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)

def supplementary():
    """Read the small CPU output bundle without loading any ML frameworks."""
    data=json.loads((HERE/'validation_records.json').read_text(encoding='utf-8'))
    for case,row in zip(['10%', '30%', '4x4'],data['robustness']):
        r,d=(row['lost'][name] for name in ('R18','DeiT'))
        if r-d!=row['difference'] or row['n']!=3925:
            raise ValueError(case)
        print('Loss (pp)',case,*(displayed(100*k/row['n']) for k in (r,d,r-d)))
    for label,row in data['scene_check'].items():
        counts=row['counts']
        if counts['tp']+len(row['miss'])!=counts['gt'] or counts['miss']!=len(row['miss']):
            raise ValueError(label)
        if sum(counts.get(k,0) for k in ('class','localization','duplicate','background'))!=len(row['examples']):
            raise ValueError(label)
        print(label,'TP / missed / duplicate',*(counts.get(k,0) for k in ('tp','miss','duplicate')))
    pose=data['full_labels']
    n=pose['val']['full']*17
    valid=sum(pose['val']['counts'][k] for k in ('1','2'))
    for j,metric in enumerate(('all0.05','all0.1')):
        for name in ('Coord','Heat','HeatFlip'):
            v=pose[name]
            if round(v['full'][metric]*n)+round(v['partial'][metric]*(valid-n))!=round(v['all'][metric]*valid):
                raise ValueError(name)
        delta=pose['HeatFlip']['full'][metric]-pose['Coord']['full'][metric]
        if round(delta*n)!=pose['paired']['change_hits'][j]:
            raise ValueError(metric)
        print('HeatFlip minus Coord, full labels',metric,displayed(100*delta),'pp')
    print('Supplementary counts verified.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', type=Path, help='Optional folder for the three figures, requires matplotlib and NumPy')
    args = parser.parse_args()
    obj = json.loads((HERE/'training_records.json').read_text(encoding='utf-8'))
    plan = obj['plan']
    if plan['seeds'] != [20261231, 20270101, 20270102] or len(obj['runs']) != 66:
        raise ValueError('Unexpected plan or number of runs')
    for name, expected in plan['sources'].items():
        if Path(name).name != name or not name.endswith('.py'):
            raise ValueError(name)
        source = (HERE/name).read_text(encoding='utf-8').encode('utf-8')
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError('Changed source: '+name)
    with TemporaryDirectory(prefix='iaml-') as folder:
        root = Path(folder)
        def dump(name, data):
            with (root/name).open('x', encoding='utf-8') as f:
                json.dump(data, f, allow_nan=False)
        dump('plan.json', plan)
        dump('duration_env.json', obj['environment'])
        allowed = {f'q{group}_{name}_{seed}_{n}.json'
                   for group, models in plan['epochs'].items()
                   for name, short, long in models for seed in plan['seeds'] for n in (short,long)}
        for r in obj['runs']:
            name = 'q{group}_{name}_{seed}_{epochs}.json'.format(**r)
            if Path(name).name != name or name not in allowed:
                raise ValueError('Unexpected record')
            dump(name, r)
        plan, runs = verify(root)
        rows = list(summarize(plan,runs))
        epochs = sum(r['epochs'] for r in runs.values())
        if len(runs) != 66 or epochs != 5232 or len(rows)!=50:
            raise ValueError('Incomplete records')
        with (HERE/'comparison.csv').open(encoding='utf-8-sig',newline='') as f:
            reference = list(csv.DictReader(f))
        if len(reference) != len(rows):
            raise ValueError('CSV length mismatch')
        print('Model / metric             short     mid    long   delta (pp)   wins')
        for row, ref in zip(rows,reference):
            if set(row) != set(ref):
                raise ValueError('CSV columns mismatch')
            for k, v in row.items():
                if isinstance(v,str):
                    ok = ref[k]==v
                else:
                    ok = math.isclose(float(ref[k]),v,abs_tol=1e-9,rel_tol=1e-10)
                if not ok:
                    raise ValueError(f"Mismatch in {row['model']} {row['metric']} {k}")
            if row['metric'] in ('top1','linear10','linear500','Dice','BF1','all0.05','all0.1'):
                label = row['model']+' / '+row['metric']
                print(f"{label:25} {displayed(row['short_mean']):6.2f}  {displayed(row['mid_mean']):6.2f}  "
                      f"{displayed(row['long_mean']):6.2f}   {displayed(row['delta_pp']):+8.2f}      {row['paired_improvements']}/3")
        print('OK: 66 runs, 5232 epochs, 50 metric rows. No training or inference performed.')
        supplementary()
        if args.figures:
            from duration_figures import render
            from shutil import copyfile
            render(root)
            args.figures.mkdir(exist_ok=True, parents=True)
            for path in root.glob('length*.png'):
                copyfile(path,args.figures/path.name)

if __name__=='__main__':
    main()
