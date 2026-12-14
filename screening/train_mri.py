"""Patient-level split of the Buda LGG dataset. No patient-level cancer labels."""
import copy
import mri
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score,roc_curve
from fetch_mri import download,ZIP
from mri import ROOT,SIZE,UNet,normalize,detection_score


def dataset():
    download()
    with ZIP.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!="cac105de01272f0ca28dc56178f8d164a7df85d118a5b4baca388d6bcb4e854e":
        raise ValueError("Source archive changed")
    cache=ZIP.with_name("slices80.npz")
    if cache.exists():
        with np.load(cache,allow_pickle=False) as old:
            if old["digest"].item()==digest:
                return old["images"],old["masks"],old["groups"],digest
    images,masks,groups=[],[],[]
    with zipfile.ZipFile(ZIP) as z:
        files=sorted(n for n in z.namelist() if n.endswith("_mask.tif") and n.startswith("kaggle_3m/"))
        for name in files:
            group="_".join(Path(name).stem.split("_")[:3])
            with Image.open(io.BytesIO(z.read(name.replace("_mask.tif",".tif")))) as im:
                assert im.size==(256,256) and len(im.getbands())==3
                img=im.getchannel(1).resize((SIZE,SIZE),Image.Resampling.BILINEAR)
            with Image.open(io.BytesIO(z.read(name))) as m:
                mask=m.convert("L").resize((SIZE,SIZE),Image.Resampling.NEAREST)
            images.append(np.asarray(img))
            masks.append(np.asarray(mask)>0)
            groups.append(group)
    print(len(files),len(set(groups)),flush=True)
    assert len(files)>3000 and len(set(groups))>=100
    np.savez_compressed(cache,images=images,masks=masks,groups=groups,digest=digest)
    return np.array(images),np.array(masks),np.array(groups),digest


def dice(pred,y):
    return 2*(pred & y).sum((1,2))/np.maximum(1,pred.sum((1,2))+y.sum((1,2)))


@torch.inference_mode()
def infer(model,x):
    model.eval()
    return torch.cat([model(b).sigmoid() for b in x.split(64)]).numpy()


def add_coverage(report,images,target,flags,predicted,d,scores):
    keep=mri.eligible(images)
    neg=keep & ~target
    pos=keep & target
    report["accepted"]=dict(n=int(keep.sum()),positives=int(pos.sum()),excluded_positive=int((~keep&target).sum()),
                            auroc=float(roc_auc_score(target[keep],scores[keep])),
                            sensitivity=float(flags[pos].mean()),specificity=float((~flags[neg]).mean()),
                            missed=int((~flags&pos).sum()),false_flags=int((flags&neg).sum()),
                            mean_dice=float(d[pos].mean()),empty_false_masks=int(predicted[neg].any((1,2)).sum()))


def train():
    torch.set_num_threads(4)
    torch.manual_seed(28)
    rng=np.random.default_rng(28)
    images,masks,groups,digest=dataset()
    subjects=rng.permutation(np.unique(groups))
    splits=[subjects[33:],subjects[22:33],subjects[:22]]
    tr,va,te=[np.flatnonzero(np.isin(groups,s)) for s in splits]
    x=normalize(images).contiguous(memory_format=torch.channels_last)
    y=torch.tensor(masks,dtype=torch.float32)
    pos=masks.any((1,2))
    model=UNet().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    best=-1
    for epoch in range(9):
        model.train()
        indices=rng.choice(tr,1280,replace=True,p=np.where(pos[tr],.65,.35)/np.where(pos[tr],.65,.35).sum())
        for batch in np.split(indices,40):
            b,truth=x[batch],y[batch]
            if rng.random()<.5:
                b,truth=b.flip(3),truth.flip(2)
            opt.zero_grad()
            logits=model(b)
            p=logits.sigmoid()
            loss=F.binary_cross_entropy_with_logits(logits,truth)+1-(2*(p*truth).sum()+1)/(p.sum()+truth.sum()+1)
            loss.backward()
            opt.step()
        prob=infer(model,x[va])
        metric=dice(prob>=.5,masks[va])[pos[va]].mean()
        print(epoch+1,round(metric,4),flush=True)
        if metric>best:
            best=metric
            state=copy.deepcopy(model.state_dict())
            best_epoch=epoch+1
    model.load_state_dict(state)
    v=infer(model,x[va])
    fpr,tpr,cuts=roc_curve(pos[va],detection_score(v))
    cut=float(cuts[np.argmax(tpr-fpr)])
    if not np.isfinite(cut):
        raise ValueError("Detection failed")
    p=infer(model,x[te])
    scores=detection_score(p)
    target=pos[te]
    flags=scores>=cut
    predicted=p>=.5
    d=dice(predicted,masks[te])
    patients=[]
    for group in splits[2]:
        ix=(groups[te]==group)&target
        if ix.any():
            patients.append(float(d[ix].mean()))
    report=dict(sha256=digest,subjects=[len(g) for g in splits],slices=[len(g) for g in (tr,va,te)],
                groups=[sorted(g.tolist()) for g in splits],epoch=best_epoch,
                validation_dice=float(best),pixel_threshold=.5,threshold=cut,auroc=float(roc_auc_score(target,scores)),
                positives=int(target.sum()),sensitivity=float(flags[target].mean()),specificity=float((~flags[~target]).mean()),
                missed=int((~flags&target).sum()),false_flags=int((flags&~target).sum()),
                mean_dice=float(d[target].mean()),median_dice=float(np.median(d[target])),
                patient_mean_dice=float(np.mean(patients)),empty_false_masks=int(predicted[~target].any((1,2)).sum()))
    add_coverage(report,images[te],target,flags,predicted,d,scores)
    print({k:v for k,v in report.items() if k!="groups"},flush=True)
    (ROOT/"examples").mkdir(exist_ok=True)
    # Predefined selection by annotation size alone.
    area=masks[te].sum((1,2))
    for label,idx in [(0,np.flatnonzero(~target & mri.eligible(images[te]))[0]),(1,np.argsort(area)[-1]),
                      (2,np.flatnonzero(target)[np.argsort(area[target])[target.sum()//2]])]:
        Image.fromarray(images[te[idx]]).save(ROOT/"examples"/f"mri-{label}.png")
        Image.fromarray(masks[te[idx]].astype("uint8")*255).save(ROOT/"examples"/f"mri-ref-{label}.png")
    np.savez_compressed(ROOT/"mri-weights.npz",**{k:v.numpy() for k,v in state.items()})
    (ROOT/"mri-v1.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    train()
