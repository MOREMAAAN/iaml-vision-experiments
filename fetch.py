"""Public inputs only. Keep archives and weights outside the repository."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen, Request
import hashlib, tarfile, zipfile, time, os, sys
D=Path(os.getenv('IAML_DATA',Path(__file__).resolve().parents[1]/'data'))
D.mkdir(exist_ok=True,parents=True)
S3='https://s3.amazonaws.com/images.cocodataset.org/'
PT='https://download.pytorch.org/models/'
sources={
'imagenette2-160.tgz':'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz',
'stl10_binary.tar.gz':'https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz',
'val2017.zip':S3+'zips/val2017.zip',
'annotations_trainval2017.zip':S3+'annotations/annotations_trainval2017.zip'}
for file in ['resnet18-f37072fd.pth','fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth','ssdlite320_mobilenet_v3_large_coco-a79551df.pth']:
    sources[file]=PT+file
for key,repo,rev in [('deit','timm/deit_tiny_patch16_224.fb_in1k','80e968688553f219e4a86f940ed945a23709c16f'),('detr','facebook/detr-resnet-50','1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b'),('sam','facebook/sam-vit-base','70c1a07f894ebb5b307fd9eaaee97b9dfc16068f')]:
    for file in (['model.safetensors'] if key=='deit' else ['config.json','preprocessor_config.json','model.safetensors']):
        sources[key+'/'+file]=f'https://huggingface.co/{repo}/resolve/{rev}/{file}'

def get(url,target,start=None,end=None):
    if target.exists() and (end is None or target.stat().st_size==end-start+1):return
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_name(target.name+'.pending')
    for i in range(6):
        try:
            headers={} if start is None else {'Range':f'bytes={start}-{end}'}
            with urlopen(Request(url,headers=headers),timeout=70) as r,tmp.open('wb') as o:
                if start is not None and (r.status!=206 or not r.headers['Content-Range'].startswith(f'bytes {start}-{end}/')):raise IOError('bad range')
                while buf:=r.read(262144):o.write(buf)
                n=int(r.headers.get('Content-Length',o.tell()))
                if not n or n!=o.tell() or (end is not None and n!=end-start+1):raise IOError('incomplete')
            tmp.replace(target);return
        except Exception as e:
            if i==5:raise
            print('retry',target.name,str(e)[:100],flush=True);time.sleep(2**i)
def fetch(name,threads=4):
    file=D/name;url=sources[name]
    lengths={'val2017.zip':815585330,'stl10_binary.tar.gz':2640397119,'annotations_trainval2017.zip':252907541,'imagenette2-160.tgz':99003388}
    if name in lengths and file.exists() and file.stat().st_size!=lengths[name]:
        file.rename(file.with_name(file.name+'.short-'+str(time.time_ns())))
    if not file.exists():
        if threads==1 or name.endswith('.json'):get(url,file)
        else:
            with urlopen(Request(url,headers={'Range':'bytes=0-0'}),timeout=60) as r:
                n=int(r.headers.get('Content-Range','/0').split('/')[-1])
            if not n:get(url,file)
            else:
                step=8*1024**2
                parts=[(file.parent/(file.name+'.chunks')/str(i),i,min(n,i+step)-1) for i in range(0,n,step)]
                with ThreadPoolExecutor(threads) as ex:list(ex.map(lambda x:get(url,*x),parts))
                tmp=file.with_name(file.name+'.assembling')
                with tmp.open('wb') as out:
                    for p,_,_ in parts:out.write(p.read_bytes())
                assert tmp.stat().st_size==n
                tmp.replace(file)
                for p,_,_ in parts:p.unlink()
                parts[0][0].parent.rmdir()
    if name in lengths:assert file.stat().st_size==lengths[name]
    with file.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    if name.endswith('.pth'):assert h.startswith(file.stem.split('-')[-1])
    if name=='stl10_binary.tar.gz':
        with file.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()=='91f7769df0f17e558f3565bffb0c7dfb'
    print(name,h,flush=True)
    flag=file.with_name(file.name+'.ready')
    if flag.exists():return
    if name.endswith(('.tgz','.tar.gz')):
        with tarfile.open(file) as ar:ar.extractall(D,filter='data')
    elif name.endswith('.zip'):
        with zipfile.ZipFile(file) as ar:ar.extractall(D)
    flag.write_text(h)
if __name__=='__main__':
    for name in sys.argv[1:] or sources:fetch(name)

