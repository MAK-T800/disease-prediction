"""Non-lab NHANES elevated HbA1c research experiment."""
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "diabetes-v1.json"
TITLE = "Diabetes screening • HbA1c"
FIELDS = {"age":"Age (whole years, 20–79)", "sex":"Recorded sex", "bmi":"BMI (kg/m²)",
          "waist":"Waist circumference (cm)", "bp":"Mean systolic BP (mmHg, first two readings)",
          "hypertension":"Ever told you have high BP?"}
GATES = {"diagnosed":"Previously diagnosed diabetes outside pregnancy?", "pregnant":"Currently pregnant?"}
SAMPLE = dict(age=48, sex=0, bmi=27, waist=91, bp=126, hypertension=0, diagnosed=0, pregnant=0)
COLUMNS = {"DEMO":"RIDAGEYR RIAGENDR RIDEXPRG WTMEC2YR RIDRETH3", "BMX":"BMXBMI BMXWAIST",
           "BPX":"BPXSY1 BPXSY2", "BPQ":"BPQ020", "DIQ":"DIQ010", "GHB":"LBXGH"}


def cohort(year, hashes):
    import pandas as pd
    suffix = {2015:"I", 2017:"J"}[year]
    frame = None
    for part, names in COLUMNS.items():
        filename = f"{part}_{suffix}.xpt"
        path = ROOT / "data" / filename
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{filename}"
            with urlopen(url, timeout=60) as response:
                raw = response.read()
            if not raw.startswith(b"HEADER RECORD"):
                raise ValueError(f"Invalid CDC download: {filename}")
            path.write_bytes(raw)
        hashes[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        table = pd.read_sas(path).set_index("SEQN")[names.split()]
        frame = table if frame is None else frame.join(table, validate="one_to_one")
    d = frame
    eligible = (d.RIDAGEYR.between(20,79) & d.DIQ010.isin([2,3]) & (d.WTMEC2YR > 0)
                & ((d.RIAGENDR == 1) | (d.RIDAGEYR > 44) | (d.RIDEXPRG == 2)))
    complete = (d.BPQ020.isin([1,2]) & d.RIAGENDR.isin([1,2]) &
                (d[["BMXBMI","BMXWAIST","BPXSY1","BPXSY2","LBXGH"]] > 0).all(axis=1))
    d = d[eligible & complete]
    x = pd.DataFrame(dict(age=d.RIDAGEYR, sex=2-d.RIAGENDR, bmi=d.BMXBMI, waist=d.BMXWAIST,
                          bp=(d.BPXSY1+d.BPXSY2)/2, hypertension=2-d.BPQ020))
    assert list(x) == list(FIELDS)
    return (x.to_numpy(), (d.LBXGH >= 5.7).to_numpy(), d.WTMEC2YR.to_numpy(),
            d.RIDRETH3.to_numpy(), dict(raw=len(frame), eligible=int(eligible.sum()), complete=len(d)))


def metrics(y, p, w):
    from sklearn.metrics import roc_auc_score, average_precision_score
    result = dict(n=len(y), positives=int(y.sum()))
    if len(np.unique(y)) < 2:
        return result
    def avg(v, mask):
        return float(np.average(v[mask], weights=w[mask])) if mask.any() else None
    pred = p >= .5
    result.update(auroc=float(roc_auc_score(y,p,sample_weight=w)),
                  average_precision=float(average_precision_score(y,p,sample_weight=w)),
                  sensitivity=avg(pred,y), specificity=avg(~pred,~y), ppv=avg(y,pred), npv=avg(~y,~pred),
                  brier=float(np.average((y-p)**2,weights=w)), mean_score=float(np.average(p,weights=w)),
                  prevalence=float(np.average(y,weights=w)),
                  uncertain_fraction=float(np.average((p>=.35)&(p<=.65),weights=w)))
    return result


def train():
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    hashes = {}
    x,y,w,_,dev = cohort(2015, hashes)
    t,z,v,eth,test = cohort(2017, hashes)
    if ARTIFACT.exists() and json.loads(ARTIFACT.read_text())["sha256"] != hashes:
        raise ValueError("Source hashes changed. Review CDC revisions before versioning a new model.")
    w = w/w.mean()
    scale = StandardScaler().fit(x,sample_weight=w)
    model = LogisticRegression(max_iter=1000).fit(scale.transform(x), y, sample_weight=w)
    lo,hi = x.min(0),x.max(0)
    keep = ((t>=lo)&(t<=hi)).all(1)
    t,z,v,eth = t[keep],z[keep],v[keep],eth[keep]
    p = model.predict_proba(scale.transform(t))[:,1]
    groups = {"20-39":t[:,0]<40,"40-64":(t[:,0]>=40)&(t[:,0]<65),"65-79":t[:,0]>=65,
              "female":t[:,1]==0,"male":t[:,1]==1}
    for code in np.unique(eth):
        groups[f"RIDRETH3_{int(code)}"] = eth==code
    baseline = LogisticRegression().fit(scale.transform(x)[:, :1], y, sample_weight=w)
    # Exploratory operating point. Keep validation-cycle outcomes out of selection.
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_curve
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(x,y):
        sc = StandardScaler().fit(x[tr],sample_weight=w[tr])
        lr = LogisticRegression(max_iter=1000).fit(sc.transform(x[tr]),y[tr],sample_weight=w[tr])
        oof[va] = lr.predict_proba(sc.transform(x[va]))[:,1]
    _, recall, cutoffs = roc_curve(y,oof,sample_weight=w,drop_intermediate=False)
    cut = float(cutoffs[np.flatnonzero(recall >= .85)[0]])
    comparison = dict(threshold=cut, sensitivity=float(np.average(p[z]>=cut,weights=v[z])),
                      specificity=float(np.average(p[~z]<cut,weights=v[~z])))
    report = dict(comparison=comparison,train_2015_16=dev,test_2017_18=test,threshold=.5,overall=metrics(z,p,v),
                  age_only=metrics(z,baseline.predict_proba(scale.transform(t)[:,:1])[:,1],v),
                  groups={k:metrics(z[m],p[m],v[m]) for k,m in groups.items()})
    artifact = dict(fields=list(FIELDS),low=lo.tolist(),high=hi.tolist(),center=scale.mean_.tolist(),
                    weights=(model.coef_[0]/scale.scale_).tolist(),intercept=float(model.intercept_[0]),
                    report=report,sha256=hashes)
    ARTIFACT.write_text(json.dumps(artifact,indent=2,allow_nan=False))
    print(report["comparison"])


def predict(values):
    a = json.loads(ARTIFACT.read_text())
    if a["fields"] != list(FIELDS):
        raise RuntimeError("Schema mismatch")
    for key in GATES:
        if type(values.get(key)) is not int or values[key] != 0:
            return dict(status="unsupported",message="Only cases without pregnancy or known diabetes are eligible. Unknown status cannot be scored.")
    for key in FIELDS:
        val = values.get(key)
        if type(val) not in (float,int) or not -1e6 < val < 1e6:
            return dict(status="unsupported",message=f"Check {FIELDS[key]}. A numeric value is required.")
    x = np.array([values[k] for k in FIELDS], dtype=float)
    if not x[0].is_integer() or x[1] not in (0,1) or x[5] not in (0,1):
        return dict(status="unsupported",message="Check whole years, recorded sex and high BP history.")
    for key,val,low,high in zip(FIELDS,x,a["low"],a["high"]):
        if not low <= val <= high:
            return dict(status="unsupported",message=f"{FIELDS[key]} outside training coverage ({low:g}–{high:g}). No score.")
    effects = (x-a["center"])*a["weights"]
    p = 1/(1+math.exp(-a["intercept"]-effects.sum()))
    uncertain = .35 <= p <= .65
    return dict(status="uncertain" if uncertain else "research",score=p,baseline=a["intercept"],
                contributions=dict(zip(FIELDS,effects.tolist())),
                message="Uncertain, see a doctor." if uncertain else "Research only. Discuss health concerns with a clinician.")


if __name__ == "__main__":
    train()
