import copy
from pathlib import Path
import hashlib
import json
import sys
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from vision import Net, tensor, ROOT, CONFIG


def skin_partitions(data):
    import pandas as pd
    base="https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/main/DermaMNIST/DermaMNIST_Analysis/"
    def metadata(file,digest):
        path=ROOT/"data"/Path(file).name
        if not path.exists():
            with urlopen(base+file,timeout=60) as r:
                path.write_bytes(r.read())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Skin metadata changed")
        return pd.read_csv(path)
    index=metadata("dermamnist_split_info.csv","0c9b1719bf04fa9ad3cdee2a852067a8b848795624e88ea794df40fd13c099f0")
    correct=metadata("CSV_files/combined_metadata_corrected-HAM10000_corrected.csv",
                     "c27194d338986463966e1694d5b49fda933222368f04b316c702ac2e8a0d4f5c")
    assert correct.groupby("lesion_id").split.nunique().max()==1
    order=["train","val","test"]
    index=pd.concat([index[index.split==s].sort_values("index") for s in order],ignore_index=True)
    index["source"]=np.arange(len(index))
    link=index.merge(correct,on="image_id",validate="one_to_one")
    images=np.concatenate([data[s+"_images"] for s in order])
    labels=np.concatenate([data[s+"_labels"].ravel() for s in order])
    expected=link.dx.map(dict(akiec=0,bcc=1,bkl=2,df=3,mel=4,nv=5,vasc=6))
    assert np.array_equal(labels[link.source],expected.values)
    for s in order:
        ix=link.loc[link.split_y==s,"source"].to_numpy()
        yield images[ix],labels[ix]


def dataset(kind):
    name,md5,_=CONFIG[kind]
    path=ROOT/"data"/f"{name}_64.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(f"https://zenodo.org/records/10519652/files/{path.name}?download=1",timeout=300) as r:
            raw=r.read()
        if hashlib.md5(raw).hexdigest()!=md5:
            raise ValueError("Dataset download changed")
        path.write_bytes(raw)
    if hashlib.md5(path.read_bytes()).hexdigest()!=md5:
        raise ValueError("Dataset checksum mismatch")
    seen=set()
    with np.load(path,allow_pickle=False) as data:
        order=["train","val","test"]
        parts=skin_partitions(data) if kind=="skin" else (
            (data[s+"_images"],data[s+"_labels"].ravel()) for s in order)
        for split,(images,labels) in zip(order,parts):
            valid=(labels!=0) if kind=="skin" else np.ones(len(labels),bool)
            indexes=[]
            for i in np.flatnonzero(valid):
                digest=hashlib.sha256(images[i].tobytes()).digest()
                if digest not in seen:
                    indexes.append(i)
                    seen.add(digest)
            images,labels=images[indexes],labels[indexes]
            print(kind,split,len(labels),"duplicates removed",int(valid.sum())-len(labels),flush=True)
            positive=np.isin(labels,[1,4]) if kind=="skin" else labels==1
            yield images,positive,labels,int(valid.sum())-len(labels)


@torch.inference_mode()
def predict(model,x):
    model.eval()
    return torch.cat([model(b).sigmoid() for b in x.split(128)]).numpy()


def train(kind):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data=dataset(kind)
    images,y,_,d1=next(data)
    val,z,_,d2=next(data)
    x,t=tensor(images),tensor(val)
    truth=torch.tensor(y,dtype=torch.float32)
    model=Net(CONFIG[kind][2])
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12)
    best=-1
    for epoch in range(12):
        model.train()
        for ix in torch.randperm(len(y)).split(96):
            b=x[ix]
            if torch.rand(())<.5:
                b=b.flip(3)
            if kind=="skin":
                b=torch.rot90(b,int(torch.randint(4,())),(2,3))
            opt.zero_grad()
            loss=torch.nn.functional.binary_cross_entropy_with_logits(model(b),truth[ix])
            loss.backward()
            opt.step()
        schedule.step()
        pred=predict(model,t)
        auc=roc_auc_score(z,pred)
        print(kind,epoch+1,round(auc,4),flush=True)
        if auc>best:
            best,best_epoch,state=auc,epoch+1,copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    fpr,tpr,cuts=roc_curve(z,predict(model,t))
    cut=float(cuts[np.argmax(tpr-fpr)])
    test,actual,labels,d3=next(data)
    p=predict(model,tensor(test))
    flag=p>=cut
    report=dict(split="corrected lesion groups" if kind=="skin" else "MedMNIST image split",train=len(y),validation=len(z),test=len(p),positives=int(actual.sum()),
                duplicate_exclusions=[d1,d2,d3],best_epoch=best_epoch,validation_auc=float(best),
                threshold=cut,auroc=float(roc_auc_score(actual,p)),
                average_precision=float(average_precision_score(actual,p)),
                sensitivity=float(flag[actual].mean()),specificity=float((~flag[~actual]).mean()),
                false_negatives=int((~flag & actual).sum()),false_positives=int((flag & ~actual).sum()),
                brier=float(np.mean((actual-p)**2)),mean_score=float(p.mean()),
                source=CONFIG[kind][0],md5=CONFIG[kind][1],
                by_label={str(i):dict(n=int((labels==i).sum()),flagged=int(flag[labels==i].sum()))
                          for i in np.unique(labels)})
    np.savez_compressed(ROOT/f"{kind}-weights.npz",**{k:v.numpy() for k,v in state.items()})
    (ROOT/f"{kind}-v1.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (ROOT/"examples").mkdir(exist_ok=True)
    for label in ([1,4,5] if kind=="skin" else [0,1]):
        Image.fromarray(test[np.flatnonzero(labels==label)[0]]).save(ROOT/"examples"/f"{kind}-{label}.png")
    print(report,flush=True)


if __name__=="__main__":
    for task in sys.argv[1:] or CONFIG:
        train(task)

