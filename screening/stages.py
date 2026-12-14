"""Three population-specific experiments with independent fitted artifacts."""
from pathlib import Path
import hashlib
import json
import math
import sys
from urllib.request import urlopen
import numpy as np

ROOT=Path(__file__).resolve().parent
AGE="Age (whole years)"
SEX="Recorded sex"


class Stage:
    def __init__(self,key,title,fields,sample,description):
        self.key=key
        self.TITLE=title
        self.FIELDS=fields
        self.SAMPLE=sample
        self.description=description
        self.GATES={"pregnant":"Currently pregnant?"} if key=="maternal" else {}
        self.ARTIFACT=ROOT/f"{key}-v1.json"

    def predict(self,data):
        if self.GATES and (type(data.get("pregnant"))!=int or data["pregnant"]!=1):
            return dict(status="unsupported",message="This research cohort requires confirmed pregnancy. No score.")
        card=json.loads(self.ARTIFACT.read_text())
        if list(self.FIELDS)!=card["fields"]:
            raise ValueError("Stage schema mismatch")
        effects={}
        for i,k in enumerate(self.FIELDS):
            val=data.get(k)
            lo,hi=card["low"][i],card["high"][i]
            if (type(val) not in (float,int) or not lo<=val<=hi or
                (k in ("age","sex","hypertension","diabetes") and not float(val).is_integer())):
                return dict(status="unsupported",message=f"Check {self.FIELDS[k]}. Training range {lo:g}–{hi:g}. No score.")
            effects[k]=(val-card["center"][i])*card["weights"][i]
        if self.GATES and data["systolic"]<=data["diastolic"]:
            return dict(status="unsupported",message="Check blood pressure values. No score.")
        score=1/(1+math.exp(-card["intercept"]-sum(effects.values())))
        uncertain=abs(score-card["report"]["threshold"])<=min(.05,card["report"]["threshold"]/2)
        return dict(score=score,status="uncertain" if uncertain else "research",baseline=card["intercept"],
                    contributions=effects,message="Uncertain. Seek clinical review." if uncertain else
                    "Research only. The score cannot rule out a health problem.")


pediatric=Stage("pediatric","Children · Low hemoglobin",
    dict(age=AGE,sex=SEX,mcv="Mean cell volume (fL)",rdw="Red cell distribution width (%)"),
    dict(age=8,sex=0,mcv=83,rdw=13),
    "Ages 5–11. Estimate whether measured hemoglobin was below 11.5 g/dL at the exam. Use the actual lab result when available. This does not identify iron deficiency.")
maternal=Stage("maternal","Pregnancy · Recorded high risk",
    dict(age=AGE,systolic="Systolic BP (mmHg)",diastolic="Diastolic BP (mmHg)",glucose="Blood glucose (mmol/L)"),
    dict(age=29,systolic=115,diastolic=75,glucose=7,pregnant=1),
    "Pregnant adults aged 18–45. Reproduce a Bangladesh dataset label. No gestational timing, complication diagnosis or prediction of maternal outcomes. Never use this for triage.")
geriatric=Stage("geriatric","Older adults · Walking difficulty",
    dict(age=AGE,sex=SEX,bmi="BMI (kg/m²)",hypertension="Ever told you have high BP?",diabetes="Diagnosed diabetes?"),
    dict(age=72,sex=1,bmi=27,hypertension=1,diabetes=0),
    "Ages 65–79. Estimate self-reported difficulty walking a quarter mile at the survey visit. Ask the person directly when possible. This does not predict falls or diagnose frailty.")
STAGES={s.key:s for s in (pediatric,maternal,geriatric)}


def get(name,url,hashes):
    file=ROOT/"data"/name
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        with urlopen(url,timeout=90) as r:
            file.write_bytes(r.read())
    hashes[name]=hashlib.sha256(file.read_bytes()).hexdigest()
    return file


def survey(task,year,hashes):
    import pandas as pd
    parts={"DEMO":"RIDAGEYR RIAGENDR RIDRETH3 WTMEC2YR"}
    child=task is pediatric
    parts.update({"CBC":"LBXHGB LBXMCVSI LBXRDW"} if child else
                 {"BMX":"BMXBMI","BPQ":"BPQ020","DIQ":"DIQ010","PFQ":"PFQ061B"})
    d=None
    for part,cols in parts.items():
        name=part+("_I.xpt" if year==2015 else "_J.xpt")
        path=get(name,f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}",hashes)
        table=pd.read_sas(path).set_index("SEQN")[cols.split()]
        d=table if d is None else d.join(table,validate="one_to_one")
    d=d[d.RIAGENDR.isin([1,2]) & (d.WTMEC2YR>0)]
    if child:
        d=d[d.RIDAGEYR.between(5,11)&(d[["LBXHGB","LBXMCVSI","LBXRDW"]]>0).all(axis=1)]
        x=[d.RIDAGEYR,2-d.RIAGENDR,d.LBXMCVSI,d.LBXRDW]
        y=d.LBXHGB<11.5
    else:
        d=d[d.RIDAGEYR.between(65,79)&d.DIQ010.isin([1,2])&d.BPQ020.isin([1,2])&
            (d.BMXBMI>0)&d.PFQ061B.isin([1,2,3,4])]
        x=[d.RIDAGEYR,2-d.RIAGENDR,d.BMXBMI,2-d.BPQ020,2-d.DIQ010]
        y=d.PFQ061B>1
    return np.column_stack(x),y.to_numpy(),d.WTMEC2YR.to_numpy(),d.RIDRETH3.to_numpy()


def pregnancy(hashes):
    import pandas as pd
    path=get("maternal.zip","https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip",hashes)
    if hashes["maternal.zip"]!="84f0de0d647bb217ff7224ff265afadf27eb65c5483baaf1cfcc59abadeb75b1":
        raise ValueError("Source changed")
    d=pd.read_csv(path)
    d=d[d.Age.between(18,45)&(d.SystolicBP>d.DiastolicBP)].copy()
    d["high"]=d.RiskLevel=="high risk"
    cols=["Age","SystolicBP","DiastolicBP","BS"]
    d=d[cols+["high"]].drop_duplicates()
    return d[cols].to_numpy(),d.high.to_numpy(),np.ones(len(d))


def train(task):
    from anemia import fit,scores,evaluate
    from sklearn.model_selection import StratifiedGroupKFold
    hashes={}
    if task is maternal:
        x,y,w=pregnancy(hashes)
        groups=np.unique(x,axis=0,return_inverse=True)[1]
        p=np.zeros(len(y))
        for tr,va in StratifiedGroupKFold(5,shuffle=True,random_state=27).split(x,y,groups):
            assert set(groups[tr]).isdisjoint(groups[va])
            p[va]=scores(x[va],fit(x[tr],y[tr],w[tr]))
        t,z,v=x,y,w
        audit={"18-29":t[:,0]<30,"30-45":t[:,0]>=30}
        cut=.5
        meta=dict(unique_profiles=len(set(groups)),evaluation="Grouped five-fold evaluation")
    else:
        x,y,w,_=survey(task,2015,hashes)
        t,z,v,eth=survey(task,2017,hashes)
        ok=((t>=x.min(0))&(t<=x.max(0))).all(1)
        meta=dict(outside=int((~ok).sum()),evaluation="NHANES 2015–16 → 2017–18")
        t,z,v,eth=t[ok],z[ok],v[ok],eth[ok]
        p=scores(t,fit(x,y,w))
        cut=float(np.average(y,weights=w))
        audit={"female":t[:,1]==0,"male":t[:,1]==1}
        audit.update({f"RIDRETH3_{int(i)}":eth==i for i in np.unique(eth)})
        audit.update({"5-7":t[:,0]<8,"8-11":t[:,0]>=8} if task is pediatric else
                     {"65-71":t[:,0]<72,"72-79":t[:,0]>=72})
    center,coef,b=fit(x,y,w)
    report=dict(**meta,train=len(x),threshold=cut,overall=evaluate(z,p,v,cut),
                groups={k:evaluate(z[m],p[m],v[m],cut) for k,m in audit.items()})
    card=dict(fields=list(task.FIELDS),low=x.min(0).tolist(),high=x.max(0).tolist(),sha256=hashes,
              report=report,weights=coef.tolist(),intercept=b,center=center.tolist())
    if task.ARTIFACT.exists() and json.loads(task.ARTIFACT.read_text())["sha256"]!=hashes:
        raise ValueError("Review changed data")
    task.ARTIFACT.write_text(json.dumps(card,indent=2,allow_nan=False))
    print(task.key,meta,len(x),cut,report["overall"],card["low"],card["high"])


if __name__=="__main__":
    for key in sys.argv[1:] or STAGES:
        train(STAGES[key])
