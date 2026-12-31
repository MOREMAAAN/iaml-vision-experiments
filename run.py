"""Run experiments independently and retain console logs, hashes and exit status."""
import argparse, subprocess, sys, time, os, json, hashlib
from pathlib import Path
from fetch import D,sources,fetch
from subsets import make,download
tasks={'1':'classify','2':'represent','3':'detect','4':'human'}
def setup(groups):
    keys=list(sources)
    for f in keys:
        if ('1' in groups and f.startswith(('imagenette','resnet','deit'))) or ('2' in groups and f.startswith('stl')) or ('3' in groups and f.startswith(('val','annotations','faster','ssd','detr'))) or ('4' in groups and f.startswith(('val','annotations','faster','sam'))):
            fetch(f)
    if set(groups)&{'3','4'}:download(make())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='?',default='1234')
    p.add_argument('--prepare',action='store_true',help='fetch inputs before running')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    assert args.groups and set(args.groups)<=set(tasks)
    if args.prepare:setup(args.groups)
    base=Path(__file__).resolve().parent
    out=Path(os.getenv('IAML_OUT',D.parent/('check' if args.smoke else 'results')))
    if args.smoke and out.name!='check':out=out/'check'
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',MPLBACKEND='Agg')
    failed=[]
    for group in args.groups:
        cmd=[sys.executable,'-u',str(base/(tasks[group]+'.py'))]
        if args.smoke:cmd.append('--smoke')
        start=time.time()
        with (out/f'q{group}.log').open('w',encoding='utf8') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            status=proc.wait()
        record={'script':tasks[group],'exit':status,'seconds':round(time.time()-start,2),'smoke':args.smoke,
                'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(base.glob('*.py'))}}
        (out/f'q{group}_status.json').write_text(json.dumps(record,indent=2))
        if status:failed.append(group)
    if failed:sys.exit('Failed: '+str(failed))
if __name__=='__main__':main()

