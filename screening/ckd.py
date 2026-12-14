"""Adult UCI CKD label experiment. Train with python ckd.py."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from cardiac import metrics

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "ckd-v1.json"
TITLE = "Chronic kidney disease"
FIELDS = {"age":"Age (whole years)", "creatinine":"Serum creatinine (mg/dL)",
          "urea":"Blood urea (mg/dL, not BUN)"}
SAMPLE = dict(age=52, creatinine=1.1, urea=38)
DIGEST = "3f0d0e5bab0f453165acfa2c77eae695393089c5b338cb4cd98339c96a26a585"


def dataset():
    path = ROOT / "data/ckd.zip"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen("https://archive.ics.uci.edu/static/public/336/chronic+kidney+disease.zip", timeout=60) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected UCI download")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CKD archive changed")
    with ZipFile(path) as archive:
        rar = archive.read("Chronic_Kidney_Disease.rar")
    rar_path = path.with_suffix(".rar")
    rar_path.write_bytes(rar)
    source = subprocess.check_output(["tar","-xOf",str(rar_path),"Chronic_Kidney_Disease/chronic_kidney_disease.arff"])
    rows = source.decode().split("@data")[1].strip().splitlines()
    counts = dict(raw=len(rows), missing_age=0, minors=0, incomplete=0)
    x, y = [], []
    for line in rows:
        row = [v.strip() for v in line.strip().rstrip(",").split(",")]
        if len(row)==26 and row[19]=="":
            del row[19]
        if len(row)!=25 or row[-1] not in ("ckd","notckd"):
            raise ValueError("Unexpected record")
        if row[0]=="?":
            counts["missing_age"] += 1
        elif float(row[0]) < 18:
            counts["minors"] += 1
        elif any(row[i]=="?" for i in (18,19,11,10)):
            counts["incomplete"] += 1
        else:
            binary = {"yes":1,"no":0}
            x.append([float(row[0]),binary[row[18]],binary[row[19]],float(row[11]),float(row[10])])
            y.append(int(row[-1]=="ckd"))
    return np.array(x), np.array(y), counts


def fit(x, y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    scale = StandardScaler().fit(x)
    model = LogisticRegression(max_iter=1000).fit(scale.transform(x),y)
    return scale.mean_, model.coef_[0]/scale.scale_, float(model.intercept_[0])


def train():
    from sklearn.model_selection import StratifiedGroupKFold
    x,y,counts = dataset()
    groups = x[:,0]
    scores = np.zeros(len(y))
    base = np.zeros(len(y))
    combined = np.zeros(len(y))
    folds = []
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,groups):
        assert set(groups[tr]).isdisjoint(groups[te])
        for cols, target in [([0,1,2],base),([0,3,4],scores),([0,1,2,3,4],combined)]:
            center,coef,b = fit(x[tr][:,cols],y[tr])
            target[te] = 1/(1+np.exp(-((x[te][:,cols]-center)@coef+b)))
        folds.append(metrics(y[te],scores[te]))
    counts["controls_with_either_history"] = int(x[y==0,1:3].any(axis=1).sum())
    x = x[:,[0,3,4]]
    center,coef,b = fit(x,y)
    ages = {"18-39":x[:,0]<40,"40-64":(x[:,0]>=40)&(x[:,0]<65),"65+":x[:,0]>=65}
    report = dict(counts=counts,threshold=.5,overall=metrics(y,scores),history_only=metrics(y,base),with_history=metrics(y,combined),
                  folds=folds,groups={k:metrics(y[m],scores[m]) for k,m in ages.items()})
    artifact = dict(fields=list(FIELDS),low=x.min(0).tolist(),high=x.max(0).tolist(),
                    center=center.tolist(),weights=coef.tolist(),intercept=b,report=report,sha256=DIGEST)
    ARTIFACT.write_text(json.dumps(artifact,indent=2,allow_nan=False))
    print(counts,report["overall"],report["history_only"],report["with_history"])


def predict(values):
    a = json.loads(ARTIFACT.read_text())
    if a["fields"] != list(FIELDS):
        raise RuntimeError("CKD schema mismatch")
    effects = {}
    for i,key in enumerate(FIELDS):
        v = values.get(key)
        lo,hi = a["low"][i],a["high"][i]
        if type(v) not in (float,int) or not lo<=v<=hi or (i==0 and not float(v).is_integer()):
            return dict(status="unsupported",message=f"Check {FIELDS[key]} Training range {lo:g}–{hi:g}. No score.")
        effects[key] = (v-a["center"][i])*a["weights"][i]
    score = 1/(1+math.exp(-a["intercept"]-sum(effects.values())))
    uncertain = .35<=score<=.65
    return dict(status="uncertain" if uncertain else "research",score=score,contributions=effects,
                baseline=a["intercept"],message="Uncertain, see a doctor." if uncertain else
                "Research only. A single visit cannot confirm or exclude chronic kidney disease.")


if __name__=="__main__":
    train()

