"""Rebuild the self-contained site in docs/ using the local MedPredict environment."""
import gzip
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from jinja2 import Template

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"pages_src"
LAB=ROOT/"screening"
DEST=ROOT/"docs"
sys.path.insert(0,str(LAB))
from server import app, MODULES, original


def pack(name,obj):
    raw=json.dumps(obj,separators=(",",":"),allow_nan=False).encode()
    (DEST/name).write_bytes(gzip.compress(raw,compresslevel=6,mtime=0))


def symptoms():
    predictor=original.get_predictor()
    lr,rf,gb=predictor.ensemble.estimators_
    def forest(t,i=0):
        if t.children_left[i]<0:
            return {str(j):round(float(v),9) for j,v in enumerate(t.value[i,0]) if v}
        assert 0<=t.threshold[i]<1
        return [int(t.feature[i]),forest(t,t.children_left[i]),forest(t,t.children_right[i])]
    def boosted(t):
        if 'leaf_value' in t:
            return t["leaf_value"]
        assert t['decision_type']=='<=' and 0<=t['threshold']<1
        return [t['split_feature'],boosted(t['left_child']),boosted(t['right_child'])]
    obj=dict(labels=predictor.label_encoder.classes_.tolist(),features=list(predictor.feature_columns),
             coefficients=lr.coef_.tolist(),bias=lr.intercept_.tolist(),
             trees=[forest(est.tree_) for est in rf.estimators_],
             weights=predictor.ensemble.weights,
             boosting=[boosted(t["tree_structure"]) for t in gb.booster_.dump_model()["tree_info"]])
    pack("ranking.bin",obj)
    shutil.copyfile(ROOT/"data/processed/symptom_catalog.json",DEST/"symptoms.json")


def network(key):
    # Fold batch normalization into each convolution, preserving NCHW kernel order.
    params=np.load(LAB/f"{key}-weights.npz",allow_pickle=False)
    layers=[]
    def block(conv,norm=None,stride=1):
        w=params[conv+".weight"]
        if norm:
            a=params[norm+".weight"]/np.sqrt(params[norm+".running_var"]+1e-5)
            b=params[norm+".bias"]-a*params[norm+".running_mean"]
            w=w*a[:,None,None,None]
        else:
            b=params[conv+".bias"]
        layers.append(dict(w=w.ravel().tolist(),b=b.tolist(),k=w.shape[2],stride=stride))
    if key=="mri":
        for stage in ["down1","down2","deep","up2","up1"]:
            for i in [0,3]:
                block(stage+"."+str(i),stage+"."+str(i+1))
        block("out")
    else:
        for i in [0,3,6,9]:
            block("encoder."+str(i),"encoder."+str(i+1),2 if i<9 else 1)
        block("head")
    pack(key+".bin",layers)


def page_links(html):
    if "</head>" not in html:
        html=html.replace('<div id="casebar">','</head><body><div id="casebar">')
    for key in [*MODULES,"symptoms"]:
        html=html.replace(f'href="/{key}"',f'href="{key}.html"').replace(f'href="/api/{key}/model"',f'href="{key}-v1.json"')
    return (html.replace('href="/#report"','href="index.html#report"').replace('href="/"','href="index.html"')
        .replace('"/static/','"').replace('fetch(', 'MedAPI(')
        .replace('Local research lab','Browser research demo')
        .replace('the local server','this browser').replace('localhost','this browser')
        .replace('Download PDF ↓','Print / Save PDF')
        .replace('</head>','<meta name="referrer" content="no-referrer"><link rel="stylesheet" href="print.css"><script src="inference.js"></script></head>')
        .replace('<body>','<body><div class="webnotice">Educational demo · Fictional inputs only. Calculations run in your browser. GitHub hosts the site and receives web requests. <a href="about.html">Privacy and credits</a></div>'))


def build():
    DEST.mkdir(exist_ok=True)
    (DEST/".nojekyll").touch()
    client=app.test_client()
    for key in ["index",*MODULES]:
        res=client.get("/" if key=="index" else "/"+key)
        assert res.status_code==200
        (DEST/f"{key}.html").write_text(page_links(res.text),encoding="utf8")
        if key!="index":
            shutil.copyfile(MODULES[key].ARTIFACT,DEST/f"{key}-v1.json")
    for key in ["xray","skin","mri"]:
        network(key)
    for path in (LAB/"examples").glob("*.png"):
        shutil.copyfile(path,DEST/path.name)
    for key in ("ecg","eeg"):
        shutil.copyfile(LAB/f"{key}-examples.json",DEST/f"{key}-examples.json")
    for filename in ["dashboard.css","cases.js","dashboard.js"]:
        s=(LAB/"static"/filename).read_text(encoding="utf-8-sig")
        if filename=="dashboard.js":
            s=s.replace("card.href='/'+k;","card.href=k+'.html';")
            s=s[:s.index(" const c=current(),id=c.id;")]+""" document.getElementById('printProfile').textContent=describeCase(current());
 window.print();
};
"""+s[s.index("document.addEventListener('click'"):]
        if filename=="cases.js":
            s=s.replace("medpredict.workspace.v1","medpredict.pages.v1")
        (DEST/filename).write_text(s,encoding="utf8")
    for f in ["inference.js","print.css","about.html","symptoms.html"]:
        if (SRC/f).exists():
            shutil.copyfile(SRC/f,DEST/f)
    p=DEST/"index.html"
    p.write_text(p.read_text(encoding="utf8").replace('<div id="entries">','<div id="printProfile"></div><div id="entries">'),encoding="utf8")
    if "--quick" not in sys.argv:
        symptoms()


if __name__=="__main__":
    build()

