"""CPU convolutional classifiers with global average pooling and class activation maps."""
from pathlib import Path
import json
from functools import lru_cache
import torch
from torch import nn
import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = {"xray": ("pneumoniamnist","8f4eceb4ccffa70c672198ea285246c6",1),
          "skin": ("dermamnist","b70a2f5635c6199aeaa28c31d7202e1f",3)}


class Net(nn.Module):
    def __init__(self, channels):
        super().__init__()
        layers=[]
        for width,stride in [(16,2),(24,2),(40,2),(48,1)]:
            layers.extend([nn.Conv2d(channels,width,3,stride,padding=1,bias=False),
                           nn.BatchNorm2d(width),nn.ReLU()])
            channels=width
        self.encoder=nn.Sequential(*layers)
        self.head=nn.Conv2d(48,1,1)

    def forward(self,x):
        return self.head(self.encoder(x)).mean((1,2,3))


def tensor(x):
    if x.ndim==3:
        x=x[...,None]
    return torch.from_numpy(x.copy()).permute(0,3,1,2).float()/127.5-1


@lru_cache(maxsize=2)
def load(kind):
    model=Net(CONFIG[kind][2])
    with np.load(ROOT/f"{kind}-weights.npz",allow_pickle=False) as arrays:
        model.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
    return model.eval(),json.loads((ROOT/f"{kind}-v1.json").read_text())


@torch.inference_mode()
def classify(kind,image):
    model,card=load(kind)
    fmap=model.encoder(tensor(image[None]))
    cam=(model.head(fmap)-model.head.bias)[0,0]
    score=float(torch.sigmoid(cam.mean()+model.head.bias[0]))
    threshold=card["threshold"]
    unsure=abs(score-threshold)<=.08
    return dict(status="uncertain" if unsure else "research",score=score,threshold=threshold,
                message="Near the experimental cutoff. Seek clinical review." if unsure else
                "Research only. This cannot establish or exclude disease.",
                activation=cam.numpy().tolist(),bias=float(model.head.bias[0]))
class ImageTask:
    FIELDS = {"pixels","modality"}

    def __init__(self,kind,title,modality,examples):
        self.kind,self.TITLE,self.modality,self.examples=kind,title,modality,examples
        self.ARTIFACT=ROOT/f"{kind}-v1.json"

    def predict(self,values):
        def reject(message):
            return dict(status="unsupported",message=message+" No score.")
        if values.get("modality")!=self.modality:
            return reject("Confirm the correct image type.")
        pixels=values.get("pixels")
        n=CONFIG[self.kind][2]
        if (type(pixels)!=list or len(pixels)!=4096*n or
                any(type(v)!=int or not 0<=v<=255 for v in pixels)):
            return reject("Expected 64 × 64 pixels in the specified format.")
        image=np.asarray(pixels,dtype=np.uint8).reshape(64,64,n)
        if image.mean(axis=2).std()<4:
            return reject("Insufficient image contrast.")
        if n==3 and np.ptp(image,axis=2).mean()<3:
            return reject("Color dermoscopy is required.")
        return classify(self.kind,image)


xray=ImageTask("xray","Pediatric chest X-ray","pediatric frontal chest radiograph",
               {0:"Normal",1:"Pneumonia"})
skin=ImageTask("skin","Skin lesion classification","color dermoscopy",
               {5:"Melanocytic nevus",4:"Melanoma",1:"Basal cell carcinoma"})
