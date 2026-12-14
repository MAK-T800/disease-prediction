"""UCI Heart Disease, Cleveland development / Hungary transfer experiment."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "cardiac-v1.json"
FIELDS = {"age": "Age (years)", "sex": "Recorded sex", "bp": "Resting systolic BP (mmHg)",
          "chol": "Total cholesterol (mg/dL)"}
TITLE = "Heart disease • UCI v1"
DIGEST = "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc"


def dataset():
    path = ROOT / "data/heart.zip"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen("https://archive.ics.uci.edu/static/public/45/heart+disease.zip", timeout=45) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Archive changed. Review source and schema before updating digest.")
    if not path.exists():
        path.write_bytes(raw)
    with ZipFile(path) as z:
        for site in ("cleveland", "hungarian"):
            data = np.genfromtxt(io.BytesIO(z.read(f"processed.{site}.data")), delimiter=",")
            x = data[:, [0, 1, 3, 4]]
            ok = np.isfinite(x).all(axis=1) & (x[:, 2:] > 0).all(axis=1)
            yield x[ok], (data[ok, -1] > 0).astype(int), len(data)


def metrics(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score
    pos = y == 1
    if len(np.unique(y)) < 2:
        return {"n": len(y), "positives": int(y.sum())}
    return dict(n=len(y), positives=int(y.sum()), auroc=float(roc_auc_score(y, p)),
                average_precision=float(average_precision_score(y, p)),
                sensitivity=float(np.mean(p[pos] >= .5)), specificity=float(np.mean(p[~pos] < .5)),
                brier=float(np.mean((p-y)**2)), mean_score=float(p.mean()), prevalence=float(y.mean()))


def train():
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    (x, y, n), (t, labels, total) = dataset()
    scaler = StandardScaler().fit(x)
    model = LogisticRegression().fit(scaler.transform(x), y)
    low, high = x.min(axis=0), x.max(axis=0)
    seen = set(map(tuple, x))
    novel = np.array([tuple(row) not in seen for row in t])
    keep = novel & ((t >= low) & (t <= high)).all(axis=1)
    test, truth = t[keep], labels[keep]
    scores = model.predict_proba(scaler.transform(test))[:, 1]
    groups = {"under_50": test[:, 0] < 50, "50_64": (test[:, 0] >= 50) & (test[:, 0] < 65),
              "65_plus": test[:, 0] >= 65, "female": test[:, 1] == 0, "male": test[:, 1] == 1}
    report = dict(train_raw=n, train_used=len(x), hungary_raw=total, complete=len(t),
                  matching_training_vectors=int((~novel).sum()), outside_after_overlap=int((novel & ~keep).sum()),
                  threshold=.5, overall=metrics(truth, scores),
                  groups={k: metrics(truth[m], scores[m]) for k,m in groups.items()})
    artifact = dict(fields=list(FIELDS), low=low.tolist(), high=high.tolist(),
                    center=scaler.mean_.tolist(), weights=(model.coef_[0]/scaler.scale_).tolist(),
                    intercept=float(model.intercept_[0]), report=report, source_sha256=DIGEST)
    ARTIFACT.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report, indent=2))


def predict(values):
    a = json.loads(ARTIFACT.read_text(encoding="utf8"))
    if a["fields"] != list(FIELDS):
        raise RuntimeError("Model schema mismatch")
    for key in FIELDS:
        value = values.get(key)
        if type(value) not in (int, float) or not -1e6 < value < 1e6:
            return {"status":"unsupported", "message":"Enter finite numeric values for all fields."}
    x = np.array([values[k] for k in FIELDS])
    if x[1] not in (0, 1) or not x[0].is_integer() or np.any(x < a["low"]) or np.any(x > a["high"]):
        return {"status":"unsupported", "message":"Outside training coverage. No score. Seek clinical review."}
    effects = (x-a["center"])*a["weights"]
    p = float(1/(1+np.exp(-a["intercept"]-effects.sum())))
    uncertain = .35 <= p <= .65
    return dict(status="uncertain" if uncertain else "research",
                message="Uncertain, see a doctor." if uncertain else "Research only. Ask a clinician about health concerns.",
                score=p, baseline=a["intercept"], contributions=dict(zip(FIELDS, effects.tolist())))


if __name__ == "__main__":
    train()
