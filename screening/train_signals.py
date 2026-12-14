"""Build subject-separated ECG and EEG experiments."""
import json
from pathlib import Path
import tempfile
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from cardiac import metrics
from signal_data import ECG, EEG, read, events, eeg_parts
from signals import ecg, eeg, features, quality, ROOT, LEADS

TEST = {"ecg":[101,106,119,205,219,233],"eeg":[9,10,11,12]}


def beats(record):
    import wfdb
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp)/str(record)
        for ext in ["hea","dat","atr"]:
            stem.with_suffix("."+ext).write_bytes(read(f"mitdb/1.0.0/{record}.{ext}"))
        r = wfdb.read_record(str(stem),layout="uniform").to_legacy_record()
        a = wfdb.read_annotations(str(stem),annotator="atr")
    assert r.fs==360 and r.sig_name[0]=="MLII" and r.units[0]=="mV"
    keep = np.isin(a.symbol,["N","V"]) & (a.sample>=108) & (a.sample+108<=r.sig_len)
    segments = r.p_signal[a.sample[keep,None]+np.arange(-108,108),0]
    yield segments[:,None,:],(np.asarray(a.symbol)[keep]=="V").astype(int),str(record)


def windows(case):
    for event in events(case):
        head,background,ictal = eeg_parts(event)
        n = int(head[252:256])
        def field(offset,width):
            return [head[256+n*offset+i*width:256+n*offset+(i+1)*width].decode().strip() for i in range(n)]
        names = field(0,16)
        if not set(LEADS).issubset(names):
            print("Excluded incompatible montage",event[0])
            continue
        ix = [names.index(k) for k in LEADS]
        assert all(field(96,8)[i]=="uV" for i in ix)
        pmin,pmax,dmin,dmax = [np.array(field(j,8),float)[ix,None] for j in (104,112,120,128)]
        for label,raw in enumerate([background,ictal]):
            values = np.frombuffer(raw,dtype="<i2").reshape(-1,n,256)[:,ix,:]
            physical = (values-dmin)*(pmax-pmin)/(dmax-dmin)+pmin
            x = physical.reshape(-1,4,len(ix),256).transpose(0,2,1,3).reshape(-1,len(ix),1024)
            yield x,np.full(len(x),label),event[0].split("/")[-1]


def train(m):
    kind = m.kind
    ids,loader = (ECG,beats) if kind=="ecg" else (EEG,windows)
    rows,labels,groups,examples,files = [],[],[],{},[]
    rejected = 0
    for subject in ids:
        for x,y,source in loader(subject):
            mask = quality(kind,x)
            rejected += int((~mask).sum())
            x,y = x[mask],y[mask]
            if len(y)==0:
                continue
            files.append(source)
            f = features(kind,x)
            rows.append(np.column_stack(list(f.values())))
            labels.extend(y)
            groups.extend([subject]*len(y))
            if subject in TEST[kind]:
                for value in np.unique(y):
                    key = str(value)
                    if key not in examples:
                        examples[key] = dict(source=source, samples=x[y==value][0].round(6).tolist(),
                                             hz=m.hz,channels=m.channels,unit=m.unit)
    x,y,g = np.vstack(rows),np.array(labels),np.array(groups)
    test = np.isin(g,TEST[kind])
    assert set(g[test])==set(TEST[kind]) and set(g)==set(ids)
    sc = StandardScaler().fit(x[~test])
    lr = LogisticRegression(max_iter=1500).fit(sc.transform(x[~test]),y[~test])
    p = lr.predict_proba(sc.transform(x))[:,1]
    report = dict(train_subjects=sorted(set(ids)-set(TEST[kind])),test_subjects=TEST[kind],
                  train_windows=int((~test).sum()),train_positives=int(y[~test].sum()),
                  rejected=rejected,files=sorted(set(files)),threshold=.5,
                  overall=metrics(y[test],p[test]),
                  groups={str(i):metrics(y[g==i],p[g==i]) for i in TEST[kind]})
    artifact = dict(fields=list(f),center=sc.mean_.tolist(),weights=(lr.coef_[0]/sc.scale_).tolist(),
                    intercept=float(lr.intercept_[0]),report=report)
    m.ARTIFACT.write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding="utf8")
    (ROOT/f"{kind}-examples.json").write_text(json.dumps(examples))
    print(kind,report["train_windows"],rejected,report["overall"])
    print([(i,a.get("sensitivity"),a.get("specificity")) for i,a in report["groups"].items()])


if __name__=="__main__":
    for key in sys.argv[1:] or ["ecg","eeg"]:
        train({"ecg":ecg,"eeg":eeg}[key])


