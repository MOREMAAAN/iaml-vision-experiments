"""Post-hoc test of visibility-conditioned PCK on the same evaluation people."""
from human import *
if __name__=='__main__':
    _,_,d,h,ids=load('val');rows={}
    for name in ['Coord','Heat','HeatFlip']:
        m=Pose(name=='Coord').to(DEV)
        m.load_state_dict(torch.load(W/(name+'.pt'),map_location=DEV,weights_only=True));m.eval()
        with torch.no_grad():
            pred=torch.cat([m(scale(x)) for x in d.split(32)])
        _,xy=pose_metrics(pred,h);dist=(xy-h[:,:,:2]).norm(dim=-1)
        rows[name]={}
        for status in [1,2]:
            mask=h[:,:,2]==status
            for part,idx in [('all',range(17)),('head',range(5)),('wrist',[9,10]),('ankle',[15,16])]:
                z=dist[:,list(idx)][mask[:,list(idx)]]
                rows[name][part+str(status)]=dict(n=len(z),pck=(z<=.1).float().mean().item() if len(z) else None)
    write('q4_visibility',rows)
