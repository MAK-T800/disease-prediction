"""Rebuild the self-contained static site in docs/ from the unified MedPredict templates."""
import gzip
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "pages_src"
LAB = ROOT / "screening"
DEST = ROOT / "docs"
sys.path.insert(0, str(LAB))
from server import app, MODULES, original  # noqa: E402


def pack(name: str, obj: object) -> None:
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
    (DEST / name).write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def export_symptoms_bundle() -> None:
    predictor = original.get_predictor()
    lr, rf, gb = predictor.ensemble.estimators_

    def forest(t, i=0):
        if t.children_left[i] < 0:
            return {str(j): round(float(v), 9) for j, v in enumerate(t.value[i, 0]) if v}
        assert 0 <= t.threshold[i] < 1
        return [int(t.feature[i]), forest(t, t.children_left[i]), forest(t, t.children_right[i])]

    def boosted(t):
        if "leaf_value" in t:
            return t["leaf_value"]
        assert t["decision_type"] == "<=" and 0 <= t["threshold"] < 1
        return [t["split_feature"], boosted(t["left_child"]), boosted(t["right_child"])]

    obj = dict(
        labels=predictor.label_encoder.classes_.tolist(),
        features=list(predictor.feature_columns),
        coefficients=lr.coef_.tolist(),
        bias=lr.intercept_.tolist(),
        trees=[forest(est.tree_) for est in rf.estimators_],
        weights=predictor.ensemble.weights,
        boosting=[boosted(t["tree_structure"]) for t in gb.booster_.dump_model()["tree_info"]],
    )
    pack("ranking.bin", obj)
    shutil.copyfile(ROOT / "data/processed/symptom_catalog.json", DEST / "symptoms.json")

    # Export compact per-disease diagnostic profiles & metadata for full client-side differential cards
    sym_payload = predictor.get_symptoms_payload()
    profiles: dict[str, list[list[float]]] = {}
    for cls_idx, d_name in enumerate(predictor.label_encoder.classes_):
        rows = []
        for f_idx in range(len(predictor.feature_columns)):
            prev = float(predictor.prob_given_disease[cls_idx, f_idx])
            if prev >= 0.08:
                w = float(predictor.diag_weight[cls_idx, f_idx])
                rows.append([f_idx, round(prev * 100.0, 0), round(w, 3)])
        rows.sort(key=lambda r: (r[2], r[1]), reverse=True)
        profiles[str(d_name)] = rows

    meta_bundle = {
        "systems": sym_payload["systems"],
        "categories": sym_payload["categories"],
        "presets": sym_payload["presets"],
        "disease_metadata": predictor.disease_metadata,
        "metrics": predictor.model_metrics,
        "profiles": profiles,
    }
    (DEST / "symptoms-meta.json").write_text(
        json.dumps(meta_bundle, separators=(",", ":")), encoding="utf8"
    )


def network(key: str) -> None:
    params = np.load(LAB / f"{key}-weights.npz", allow_pickle=False)
    layers = []

    def block(conv, norm=None, stride=1):
        w = params[conv + ".weight"]
        if norm:
            a = params[norm + ".weight"] / np.sqrt(params[norm + ".running_var"] + 1e-5)
            b = params[norm + ".bias"] - a * params[norm + ".running_mean"]
            w = w * a[:, None, None, None]
        else:
            b = params[conv + ".bias"]
        layers.append(dict(w=w.ravel().tolist(), b=b.tolist(), k=w.shape[2], stride=stride))

    if key == "mri":
        for stage in ["down1", "down2", "deep", "up2", "up1"]:
            for i in [0, 3]:
                block(stage + "." + str(i), stage + "." + str(i + 1))
        block("out")
    else:
        for i in [0, 3, 6, 9]:
            block("encoder." + str(i), "encoder." + str(i + 1), 2 if i < 9 else 1)
        block("head")
    pack(key + ".bin", layers)


def page_links(html: str, is_symptoms: bool = False) -> str:
    if "</head>" not in html:
        html = html.replace('<header class="site-header"', '</head><body><header class="site-header"')
    for key in [*MODULES, "symptoms"]:
        html = html.replace(f'href="/{key}"', f'href="{key}.html"').replace(
            f'href="/api/{key}/model"', f'href="{key}-v1.json"'
        )
    extra_scripts = '<script src="nlp.js"></script>' if is_symptoms else ""
    return (
        html.replace('href="/#report"', 'href="index.html#report"')
        .replace('href="/"', 'href="index.html"')
        .replace('"/original/css/styles.css"', '"symptoms.css"')
        .replace('"/original/js/app.js"', '"symptoms-app.js"')
        .replace('"/static/', '"')
        .replace("fetch(", "MedAPI(")
        .replace("Local research lab", "Browser research demo")
        .replace("the local server", "this browser")
        .replace("localhost", "this browser")
        .replace("Download PDF ↓", "Print / Save PDF")
        .replace(
            "</head>",
            f'<meta name="referrer" content="no-referrer"><link rel="stylesheet" href="print.css"><script src="inference.js"></script>{extra_scripts}</head>',
        )
        .replace(
            "<body>",
            '<body><div class="webnotice">Educational demo · Fictional inputs only. 100% of calculations run locally in your browser. <a href="about.html">Privacy &amp; credits</a></div>',
        )
    )


def build() -> None:
    DEST.mkdir(exist_ok=True)
    (DEST / ".nojekyll").touch()
    client = app.test_client()

    # Render index, all 12 clinical/imaging modules, AND the unified /symptoms page!
    for key in ["index", *MODULES, "symptoms"]:
        res = client.get("/" if key == "index" else "/" + key)
        assert res.status_code == 200, f"Failed to render {key}: {res.status_code}"
        (DEST / f"{key}.html").write_text(
            page_links(res.text, is_symptoms=(key == "symptoms")), encoding="utf8"
        )
        if key not in ("index", "symptoms"):
            shutil.copyfile(MODULES[key].ARTIFACT, DEST / f"{key}-v1.json")

    # Copy symptom checker CSS & JS transformed for MedAPI
    shutil.copyfile(ROOT / "static/css/styles.css", DEST / "symptoms.css")
    app_js = (ROOT / "static/js/app.js").read_text(encoding="utf8").replace("fetch(", "MedAPI(")
    (DEST / "symptoms-app.js").write_text(app_js, encoding="utf8")

    for key in ["xray", "skin", "mri"]:
        network(key)
    for path in (LAB / "examples").glob("*.png"):
        shutil.copyfile(path, DEST / path.name)
    for key in ("ecg", "eeg"):
        shutil.copyfile(LAB / f"{key}-examples.json", DEST / f"{key}-examples.json")

    for filename in ["dashboard.css", "cases.js", "dashboard.js"]:
        s = (LAB / "static" / filename).read_text(encoding="utf-8-sig")
        if filename == "dashboard.js":
            s = s.replace('card.href = "/" + k;', 'card.href = k + ".html";')
        if filename == "cases.js":
            s = s.replace("medpredict.workspace.v1", "medpredict.pages.v1")
        (DEST / filename).write_text(s, encoding="utf8")

    for f in ["inference.js", "nlp.js", "print.css", "about.html"]:
        if (SRC / f).exists():
            shutil.copyfile(SRC / f, DEST / f)

    if "--quick" not in sys.argv:
        export_symptoms_bundle()
    print(f"Static browser site successfully built in {DEST}")


if __name__ == "__main__":
    build()
