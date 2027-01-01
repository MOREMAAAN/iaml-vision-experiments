"""Shared measurement and logging conventions."""
import os,time,random,json,sys,platform
from pathlib import Path
from fetch import D
from subsets import SEED
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision as tv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
cv2.setNumThreads(0)
SMOKE='--smoke' in sys.argv
DEV='cuda' if torch.cuda.is_available() else 'cpu'
OUT=Path(os.getenv('IAML_OUT',D.parent/('check' if SMOKE else 'results')))
if SMOKE and OUT.name!='check': OUT=OUT/'check'
OUT.mkdir(exist_ok=True,parents=True)
W=D/('check_weights' if SMOKE else 'weights')
W.mkdir(exist_ok=True)
def seed(value=SEED):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
seed()
def write(name,value):
    p=OUT/(name+'.json')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=1,ensure_ascii=False,allow_nan=False,default=lambda v:v.item()),encoding='utf8')
    tmp.replace(p)
def info(tag):
    if not SMOKE and DEV!='cuda':raise RuntimeError('GPU required for the timed study. CPU is supported for --smoke.')
    write(tag+'_env',dict(smoke=SMOKE,seed=SEED,torch=str(torch.__version__),vision=str(tv.__version__),python=platform.python_version(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if DEV=='cuda' else 'CPU'))
def sync():
    if DEV=='cuda':torch.cuda.synchronize()
def amp():
    return torch.autocast(device_type=DEV,dtype=torch.bfloat16,enabled=DEV=='cuda')
@torch.no_grad()
def measure(model,fn,flops=True):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    for _ in range(1 if SMOKE else 5):fn()
    sync()
    if DEV=='cuda':
        resident=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(2 if SMOKE else 30):
        t=time.perf_counter();fn();sync();times.append((time.perf_counter()-t)*1e3)
    result=dict(ms=float(np.median(times)),params_M=sum(p.numel() for p in model.parameters())/1e6,peak_MiB=torch.cuda.max_memory_allocated()/2**20 if DEV=='cuda' else None)
    if DEV=='cuda':
        model_size=sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers()))
        result['process_peak_MiB']=result['peak_MiB']
        result['peak_MiB']=(torch.cuda.max_memory_allocated()-resident+model_size)/2**20
    if flops:
        with FlopCounterMode(display=False) as c:fn()
        result['GFLOPs']=c.get_total_flops()/1e9
    return result
def image(p):
    bgr=cv2.imdecode(np.fromfile(str(p),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:raise ValueError(p)
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
def tensor(arr):
    return torch.as_tensor(np.ascontiguousarray(arr),device=DEV)
def scale(x):
    x=x.float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def savefig(name):
    plt.tight_layout();plt.savefig(OUT/(name+'.png'),dpi=170,bbox_inches='tight');plt.close()
def curve(name,logs,y):
    plt.figure(figsize=(6,3.1))
    for i,(label,rows) in enumerate(logs.items()):
        plt.plot(range(1,len(rows)+1),[row[y] for row in rows],['-','--','-.',':'][i%4],color='k' if i<4 else '.5',label=label,marker='o',ms=2)
    plt.xlabel('Epoch');plt.ylabel(y);plt.legend(fontsize=7,ncol=2);savefig(name)
def batches(n,b,shuffle=True):
    idx=torch.randperm(n,device=DEV) if shuffle else torch.arange(n,device=DEV)
    return idx.split(b)
def flip(x):
    return torch.where(torch.rand(len(x),1,1,1,device=DEV)<.5,x.flip(-1),x)

