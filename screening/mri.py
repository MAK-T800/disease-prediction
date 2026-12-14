"""2-D FLAIR slice research model."""
import json
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fetch_mri import DATA

ROOT=DATA.parent
ARTIFACT=ROOT/"mri-v1.json"
TITLE="Brain MRI · FLAIR segmentation"
FIELDS={"pixels","modality"}
SIZE=80


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1=block(1,8)
        self.down2=block(8,16)
        self.deep=block(16,32)
        self.up2=block(48,16)
        self.up1=block(24,8)
        self.out=nn.Conv2d(8,1,1)

    def forward(self,x):
        a=self.down1(x)
        b=self.down2(F.max_pool2d(a,2))
        c=self.deep(F.max_pool2d(b,2))
        d=self.up2(torch.cat([F.interpolate(c,scale_factor=2),b],1))
        return self.out(self.up1(torch.cat([F.interpolate(d,scale_factor=2),a],1)))[:,0]


def eligible(images):
    return (images.std((1,2))>=3)&(np.percentile(images,99,axis=(1,2))>=8)


def normalize(images):
    x=images.astype("float32")
    denom=np.maximum(np.percentile(x,99,axis=(1,2),keepdims=True),1)
    return torch.tensor(np.clip(x/denom,0,2),dtype=torch.float32)[:,None]


def detection_score(p):
    return np.partition(p.reshape(len(p),-1),-16,axis=1)[:,-16:].mean(1)


@lru_cache(maxsize=1)
def load():
    model=UNet()
    with np.load(ROOT/"mri-weights.npz",allow_pickle=False) as data:
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return model.eval(),json.loads(ARTIFACT.read_text())


@torch.inference_mode()
def predict(values):
    raw=values.get("pixels")
    if (values.get("modality")!="axial-flair" or type(raw)!=list or len(raw)!=SIZE**2
        or any(type(n)!=int or not 0<=n<=255 for n in raw)):
        return dict(status="unsupported",message="Expected an 80 × 80 grayscale axial FLAIR slice.")
    x=np.array(raw).reshape(1,SIZE,SIZE)
    if not eligible(x)[0]:
        return dict(status="unsupported",message="Insufficient contrast. No mask produced.")
    model,card=load()
    p=model(normalize(x)).sigmoid().numpy()
    mask=p[0]>=card["pixel_threshold"]
    score=float(detection_score(p)[0])
    cut=card["threshold"]
    uncertain=abs(score-cut)<.08 or (score>=cut)!=bool(mask.any())
    return dict(status="uncertain" if uncertain else "research",score=score,threshold=cut,
                mask=mask.astype(int).ravel().tolist(),area=int(mask.sum()),
                message="Uncertain slice. Seek specialist review." if uncertain else
                "A slice score cannot establish tumor presence, grade or absence.")
