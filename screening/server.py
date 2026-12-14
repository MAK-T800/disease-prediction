import json
import os
import sys
from pathlib import Path
from catalogue import CATALOG,TAGS,summary
from reports import report
from flask import render_template_string
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(1,str(PROJECT))
import app as original
from flask import Flask, send_file, jsonify, request, render_template, make_response
import cardiac
import mri
from stages import STAGES
import diabetes
import ckd
import anemia
from vision import xray, skin
from signals import ecg, eeg, ROOT

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 524288
MODULES = {"cardiac": cardiac, "diabetes": diabetes, "ckd": ckd, "anemia": anemia, "ecg": ecg, "eeg": eeg, "xray": xray, "skin": skin, "mri": mri, **STAGES}
NOTICE = "Screening aid, not a diagnosis. De-identified research examples only. No clinical use."


ALLOWED_ORIGINS = [
    o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]


def _cors_origin() -> str | None:
    if "*" in ALLOWED_ORIGINS:
        return "*"
    origin = request.headers.get("Origin", "")
    return origin if origin in ALLOWED_ORIGINS else None


@app.before_request
def handle_preflight():
    if request.method == "OPTIONS" and request.path.startswith("/api/"):
        resp = make_response("", 204)
        return resp
    return None


@app.after_request
def privacy(response):
    response.headers["Cache-Control"] = "no-store"
    if request.path.startswith("/api/"):
        origin = _cors_origin()
        if origin:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response.headers["Access-Control-Expose-Headers"] = "Content-Disposition"
            if origin != "*":
                response.headers["Vary"] = "Origin"
    return response


@app.get("/")
def dashboard():
    return render_template("dashboard.html",catalogue=CATALOG,tags=TAGS)


@app.get("/symptoms")
def symptoms():
    html=(PROJECT/"templates"/"index.html").read_text(encoding="utf8")
    html="\n".join(line for line in html.splitlines() if "fonts.google" not in line and "fonts.gstatic" not in line)
    html=html.replace("/static/","/original/").replace("</head>",'<link rel="stylesheet" href="/static/dashboard.css"></head>').replace("<body>","<body>{% include 'casebar.html' %}")
    return render_template_string(html,name="symptoms")


@app.get("/original/<path:asset>")
def original_assets(asset):
    if asset not in ("css/styles.css","js/app.js"):
        return {},404
    return send_file(PROJECT/"static"/asset)


for endpoint in ("symptoms","model-info","health","extract-symptoms"):
    fn=getattr(original,"api_"+endpoint.replace("-","_"))
    app.add_url_rule("/api/"+endpoint,view_func=fn,methods=["POST" if endpoint=="extract-symptoms" else "GET"])


@app.post("/api/predict")
def symptoms_result():
    payload=request.get_json(silent=True)
    if not isinstance(payload,dict):
        return {"error":"Expected a JSON object."},400
    result=original.api_predict().get_json()
    return jsonify(**result,summary=summary("symptoms",result,{}))


@app.post("/api/report.pdf")
def export_pdf():
    payload=request.get_json(silent=True)
    try:
        stream=report(payload)
    except (ValueError,TypeError,KeyError,AttributeError):
        return {"error":"Select valid results from one case."},400
    return send_file(stream,mimetype="application/pdf",as_attachment=True,
                     download_name=payload["id"]+".pdf")


@app.get("/<name>")
def home(name="cardiac"):
    if name not in MODULES:
        return {}, 404
    m = MODULES[name]
    if m is mri:
        return render_template("mri.html",name=name,notice=NOTICE,report=json.loads(m.ARTIFACT.read_text()))
    if m in (xray,skin):
        report=json.loads(m.ARTIFACT.read_text())
        return render_template("vision.html",m=m,name=name,report=report,notice=NOTICE)
    if m in (ecg,eeg):
        report = json.loads(m.ARTIFACT.read_text(encoding="utf8"))["report"]
        return render_template("signals.html", m=m, name=name, report=report, notice=NOTICE)
    sample = getattr(m, "SAMPLE", dict(age=54,sex=1,bp=132,chol=220))
    return render_template("lab.html", m=m, name=name, sample=sample, gates=getattr(m,"GATES",{}), notice=NOTICE)


@app.get("/api/<name>/image/<int:label>")
def reference_image(name,label):
    if name in ("mri","mri-ref") and label in (0,1,2):
        return send_file(ROOT/"examples"/f"{name}-{label}.png",mimetype="image/png")
    if name not in ("skin","xray") or label not in MODULES[name].examples:
        return {},404
    return send_file(ROOT/"examples"/f"{name}-{label}.png",mimetype="image/png")


@app.get("/api/<name>/examples")
def examples(name):
    if name not in ("ecg","eeg"):
        return {},404
    return jsonify(json.loads((ROOT/f"{name}-examples.json").read_text()))


@app.get("/api/<name>/model")
def info(name):
    if name not in MODULES:
        return {}, 404
    return jsonify(json.loads(MODULES[name].ARTIFACT.read_text(encoding="utf8")))


@app.post("/api/<name>/predict")
def predict(name):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {"message":"Expected JSON object."}, 400
    flags = ("chest_pain", "stroke_signs")
    if any(data.get(k) is True for k in flags):
        return dict(status="emergency", message="Possible emergency. In India call 112 immediately. Do not wait for a score.", notice=NOTICE)
    if any(data.get(k) is not False for k in flags):
        return {"message":"Check both emergency questions before scoring."}, 400
    if name not in MODULES:
        return {}, 404
    module = MODULES[name]
    if set(data) - set(flags) - set(module.FIELDS) - set(getattr(module,"GATES",{})):
        return {"message":"Unexpected fields. Do not send identifiers."}, 400
    result=module.predict(data)
    return jsonify(**result,notice=NOTICE,module=name,summary=summary(name,result,data))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=False)


