"""NHANES low hemoglobin research module. Run directly to rebuild."""
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "anemia-v1.json"
TITLE = "Anemia • Low hemoglobin"
FIELDS = {"age":"Age (whole years, 20–44)", "sex":"Recorded sex",
          "iron":"Iron from food and drinks (mg, previous day)",
          "mcv":"Mean cell volume (fL)", "rdw":"Red cell distribution width (%)"}
GATES = {"pregnant":"Currently pregnant?"}
SAMPLE = dict(age=32, sex=0, iron=12, mcv=84, rdw=14, pregnant=0)
COLUMNS = {"DEMO":"RIDAGEYR RIAGENDR RIDEXPRG RIDRETH3", "CBC":"LBXHGB LBXMCVSI LBXRDW",
           "DR1TOT":"DR1TIRON DR1DRSTZ WTDRD1"}


def low_hb(hb, sex):
    return hb < np.where(sex == 0, 12., 13.)


def cohort(year, hashes):
    import pandas as pd
    suffix = {2015:"I",2017:"J"}[year]
    frame = None
    for part, names in COLUMNS.items():
        filename = f"{part}_{suffix}.xpt"
        path = ROOT / "data" / filename
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{filename}"
            with urlopen(url,timeout=60) as response:
                raw = response.read()
            if not raw.startswith(b"HEADER RECORD"):
                raise ValueError(f"Invalid NHANES file {filename}")
            path.write_bytes(raw)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        table = pd.read_sas(path).set_index("SEQN")[names.split()]
        frame = table if frame is None else frame.join(table,validate="one_to_one")
    d = frame
    eligible = d.RIDAGEYR.between(20,44) & ((d.RIAGENDR==1) | ((d.RIAGENDR==2)&(d.RIDEXPRG==2)))
    complete = ((d.WTDRD1>0) & (d.DR1DRSTZ==1) & (d.DR1TIRON>=0)
                & (d[["LBXHGB","LBXMCVSI","LBXRDW"]]>0).all(axis=1))
    d = d[eligible & complete]
    x = pd.DataFrame(dict(age=d.RIDAGEYR, sex=2-d.RIAGENDR, iron=d.DR1TIRON,
                          mcv=d.LBXMCVSI, rdw=d.LBXRDW))
    assert list(x)==list(FIELDS)
    return (x.to_numpy(), low_hb(d.LBXHGB.to_numpy(),x.sex.to_numpy()),d.WTDRD1.to_numpy(),
            d.RIDRETH3.to_numpy(),dict(raw=len(frame),eligible=int(eligible.sum()),complete=len(d)))


def fit(x,y,w):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    scale = StandardScaler().fit(x,sample_weight=w)
    model = LogisticRegression(max_iter=1000).fit(scale.transform(x),y,sample_weight=w/w.mean())
    return scale.mean_, model.coef_[0]/scale.scale_, float(model.intercept_[0])


def scores(x,params):
    center,coef,b = params
    return 1/(1+np.exp(-((x-center)@coef+b)))


def evaluate(y,p,w,cut):
    from sklearn.metrics import roc_auc_score,average_precision_score
    result = dict(n=len(y),positives=int(y.sum()))
    if len(np.unique(y))<2:
        return result
    pred = p>=cut
    def avg(a,m):
        return float(np.average(a[m],weights=w[m])) if m.any() else None
    result.update(auroc=float(roc_auc_score(y,p,sample_weight=w)),
                  average_precision=float(average_precision_score(y,p,sample_weight=w)),
                  sensitivity=avg(pred,y),specificity=avg(~pred,~y),ppv=avg(y,pred),npv=avg(~y,~pred),
                  brier=float(np.average((y-p)**2,weights=w)),mean_score=float(np.average(p,weights=w)),
                  prevalence=float(np.average(y,weights=w)))
    return result


def train():
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_curve
    hashes = {}
    x,y,w,_,dev = cohort(2015,hashes)
    oof = np.empty(len(y))
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
        oof[va] = scores(x[va],fit(x[tr],y[tr],w[tr]))
    _,recall,cuts = roc_curve(y,oof,sample_weight=w,drop_intermediate=False)
    cut = float(cuts[np.flatnonzero(recall>=.85)[0]])
    params = fit(x,y,w)
    center,coef,b = params
    lo,hi = x.min(0),x.max(0)
    t,z,v,eth,test = cohort(2017,hashes)
    if ARTIFACT.exists() and json.loads(ARTIFACT.read_text())["sha256"] != hashes:
        raise ValueError("NHANES sources changed. Review before creating a new version.")
    keep = ((t>=lo)&(t<=hi)).all(axis=1)
    t,z,v,eth = t[keep],z[keep],v[keep],eth[keep]
    p = scores(t,params)
    groups = {"20-29":t[:,0]<30,"30-44":t[:,0]>=30,"female":t[:,1]==0,"male":t[:,1]==1}
    groups.update({f"RIDRETH3_{int(i)}":eth==i for i in np.unique(eth)})
    report = dict(train_2015_16=dev,test_2017_18=test,threshold=cut,overall=evaluate(z,p,v,cut),
                  groups={k:evaluate(z[m],p[m],v[m],cut) for k,m in groups.items()})
    for key,cols in {"without_cbc":[0,1,2],"without_iron":[0,1,3,4]}.items():
        pred = scores(t[:,cols],fit(x[:,cols],y,w))
        report[key] = {"auroc":evaluate(z,pred,v,cut)["auroc"]}
    artifact = dict(fields=list(FIELDS),low=lo.tolist(),high=hi.tolist(),center=center.tolist(),
                    weights=coef.tolist(),intercept=b,report=report,sha256=hashes)
    ARTIFACT.write_text(json.dumps(artifact,indent=2,allow_nan=False))
    print(dev,test,report["overall"],report["without_cbc"],report["without_iron"],cut)
    print(report["groups"]["male"],report["groups"]["female"],lo,hi)


def predict(values):
    a = json.loads(ARTIFACT.read_text())
    if a["fields"] != list(FIELDS):
        raise RuntimeError("Anemia schema mismatch")
    if type(values.get("pregnant")) is not int or values["pregnant"] != 0:
        return dict(status="unsupported",message="Pregnancy or unknown pregnancy status. No score.")
    effects = {}
    for i,key in enumerate(FIELDS):
        val = values.get(key)
        lo,hi = a["low"][i],a["high"][i]
        if (type(val) not in (int,float) or not lo<=val<=hi or
                (i<2 and not float(val).is_integer())):
            return dict(status="unsupported",message=f"Check {FIELDS[key]}. Training range {lo:g}–{hi:g}. No score.")
        effects[key] = (val-a["center"][i])*a["weights"][i]
    score = 1/(1+math.exp(-a["intercept"]-sum(effects.values())))
    uncertain = abs(score-a["report"]["threshold"])<=.02
    return dict(status="uncertain" if uncertain else "research",score=score,
                contributions=effects,baseline=a["intercept"],
                message="Near the experimental cutoff. Uncertain, see a doctor." if uncertain else
                "Research only. This cannot confirm or exclude anemia or identify its cause.")


if __name__=="__main__":
    train()
