"""Shared offline waveform features and inference. Channels by time."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LEADS = "FP1-F7 F7-T7 T7-P7 P7-O1 FP2-F8 F8-T8 T8-P8 P8-O2".split()


def features(kind, x):
    # x is batch x channel x time
    if kind == "ecg":
        y = x[:,0,:]
        y = y - np.median(y,axis=1,keepdims=True)
        core = y[:,72:144]
        peak = np.maximum(abs(core).max(1),1e-6)
        z = core / peak[:,None]
        slope = np.diff(z,axis=1)
        return {"Peak magnitude":peak, "Peak polarity":z.max(1)+z.min(1),
                "Half-height width":(abs(z)>.5).mean(1),
                "Steepest slope":abs(slope).max(1),
                "Slope energy":(slope**2).mean(1),
                "Central energy":(z[:,25:47]**2).mean(1),
                "Early energy":(z[:,:25]**2).mean(1),
                "Late energy":(z[:,47:]**2).mean(1),
                "Recovery magnitude":abs(y[:,144:192]).mean(1)/peak,
                "Recovery polarity":y[:,144:192].mean(1)/peak}
    y = x - x.mean(2,keepdims=True)
    power = abs(np.fft.rfft(y*np.hanning(1024),axis=2))**2
    spectrum = power[:,:,4:180]
    prob = spectrum / np.maximum(spectrum.sum(2,keepdims=True),1e-12)
    measures = {"Log amplitude":np.log1p(y.std(2)),
                "Log line length":np.log1p(abs(np.diff(y,axis=2)).mean(2)),
                "Spectral entropy":-(prob*np.log(prob+1e-12)).sum(2)}
    for a,b in [(1,4),(4,8),(8,13),(13,30),(30,45)]:
        measures[f"{a}–{b} Hz fraction"] = prob[:,:,(a-1)*4:(b-1)*4].sum(2)
    return {f"{label} · {stat}":func(v,axis=1) for label,v in measures.items()
            for stat,func in [("median",np.median),("max",np.max)]}


def quality(kind,x):
    span = np.ptp(x,axis=2)
    floor,limit = (.05,6) if kind=="ecg" else (1,2000)
    valid = ((span>=floor)&(span<=limit)&(np.abs(x).max(2)<=limit)).all(1)
    if kind=="ecg":
        relative = abs(x[:,0,:]-np.median(x[:,0,:],axis=1,keepdims=True))
        valid &= relative[:,72:144].max(1)>=.35*span[:,0]
    return valid


class Signal:
    FIELDS = {"samples","hz","channels","unit"}

    def __init__(self,kind):
        self.kind = kind
        self.ARTIFACT = ROOT / f"{kind}-v1.json"
        self.TITLE,self.channels,self.hz,self.unit,self.length = (
            ("ECG · Ventricular beats",["MLII"],360,"mV",216) if kind=="ecg" else
            ("EEG · Seizure windows",LEADS,256,"uV",1024))

    def reject(self,reason):
        return dict(status="unsupported",message=reason+" No score.")

    def predict(self,values):
        if any(values.get(k)!=getattr(self,k) for k in ("hz","channels","unit")):
            return self.reject("Check sampling frequency, channel order and units.")
        data = values.get("samples")
        if (type(data)!=list or len(data)!=len(self.channels) or
                any(type(row)!=list or len(row)!=self.length or
                    any(type(v) not in (int,float) or not -1e5<v<1e5 for v in row)
                    for row in data)):
            return self.reject("Invalid dimensions or nonnumeric waveform.")
        x = np.array([data],dtype=float)
        if not quality(self.kind,x)[0]:
            return self.reject("Check for a flat channel, extreme amplitude or misplaced beat.")
        a = json.loads(self.ARTIFACT.read_text())
        f = features(self.kind,x)
        if list(f)!=a["fields"]:
            raise ValueError("Incompatible signal artifact")
        vector = np.array([v[0] for v in f.values()])
        effects = (vector-a["center"])*a["weights"]
        p = float(1/(1+np.exp(-np.clip(a["intercept"]+effects.sum(),-50,50))))
        unsure = .35<=p<=.65
        return dict(status="uncertain" if unsure else "research",score=p,baseline=a["intercept"],
                    contributions=dict(zip(f,effects.tolist())),
                    message="Uncertain. Seek clinical review." if unsure else
                    "Research score only. This cannot confirm or exclude disease.")


ecg,eeg = Signal("ecg"),Signal("eeg")
