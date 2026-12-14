"""Shared research catalogue and deliberately small case summaries."""
from datetime import datetime, timezone

# Display title, group, research question, minimum and maximum age, availability tag, caveat.
CATALOG = {
    "symptoms": ("Symptom explorer", "Symptoms", "Rank 66 conditions from symptoms or a short description.", None,None,"symptoms","Synthetic training overlap. Rankings are not clinical probabilities."),
    "cardiac": ("Heart disease", "Clinical data", "Explore the UCI heart disease label.",29,77,"chol","At 0.50 only 1 of 12 female positives was identified."),
    "diabetes": ("Elevated HbA1c", "Clinical data", "Estimate the same-visit HbA1c label from non-lab inputs.",20,79,"vitals","No known diabetes or pregnancy. At 0.50 about three quarters of positives were missed."),
    "ckd": ("Kidney disease", "Clinical data", "Explore a CKD label from creatinine and blood urea.",19,90,"renal","Single-site label. One visit cannot confirm chronicity."),
    "anemia": ("Low hemoglobin", "Clinical data", "Explore the adult label from CBC and dietary iron.",20,44,"iron","Nonpregnant adults only. Most flags were false positives."),
    "pediatric": ("Pediatric anemia", "Life stages", "Explore low hemoglobin from MCV and RDW.",5,11,"cbc","Only 37 positive test cases. Weighted PPV was 9.2%."),
    "maternal": ("Maternal risk", "Life stages", "Explore a pregnancy dataset label from BP and glucose.",18,45,"glucose","Missed 37 of 66 high-risk labels. Never use for pregnancy triage."),
    "geriatric": ("Walking difficulty", "Life stages", "Study reported mobility using BMI and health history.",65,79,"history","Self-reported walking difficulty. No fall prediction."),
    "ecg": ("ECG beats", "Signals", "Compare a centered MLII beat with a ventricular beat.",None,None,"ecg","Only two beat classes. Requires an annotated center."),
    "eeg": ("EEG windows", "Signals", "Compare four seconds of eight-channel EEG with seizure windows.",None,None,"eeg","Missed all nine seizure windows for one test participant."),
    "xray": ("Chest X-ray", "Imaging", "Compare pediatric pneumonia and normal radiographs.",None,None,"xray","Pediatric films only. Missed 11 of 387 pneumonia images."),
    "skin": ("Skin lesions", "Imaging", "Compare melanoma or basal cell carcinoma with selected benign lesions.",None,None,"skin","Dermoscopy only. Missed 12 malignant examples."),
    "mri": ("Brain MRI", "Imaging", "Segment FLAIR abnormalities on one axial slice.",None,None,"mri","Glioma cohort only. Slice masks cannot diagnose tumors.")
}
TAGS = dict(symptoms="Symptoms",chol="BP + cholesterol",vitals="BP + waist + BMI",renal="Creatinine + urea",
            iron="CBC + dietary iron",cbc="CBC indices",glucose="BP + glucose",history="BMI + history",
            ecg="MLII beat",eeg="8-channel EEG",xray="Pediatric X-ray",skin="Dermoscopy",mri="Axial FLAIR")


def summary(key,result,inputs):
    item=dict(key=key,when=datetime.now(timezone.utc).isoformat(timespec="minutes"),
              profile={},status=result.get("status","research"),details=[])
    if key=="symptoms":
        if not result.get("ok"):
            return None
        triage=result["triage"]
        item["status"]=triage["level"]
        item["headline"]=triage["title"]
        active=result["active_symptoms"]
        item["tags"]=[s["slug"] for s in active]
        item["details"]=["Selected: "+", ".join(s["label"] for s in active[:10])+
                         (f" (+{len(active)-10} more)" if len(active)>10 else "")]
        if triage["level"]=="emergency":
            item["details"].insert(0,"Possible emergency. In India call 112 immediately.")
        else:
            item["details"].extend(f'{r["rank"]}. {r["disease"]} ({r["probability"]:.1f}% model weight)'
                                   for r in result["predictions"][:3])
        return item
    if "score" not in result:
        return None
    item["profile"]={k:inputs[k] for k in ("age","sex","pregnant","diagnosed") if k in inputs}
    if key=="geriatric": item["profile"]["diagnosed"]=inputs["diabetes"]
    item["headline"]=f'Research score {result["score"]:.3f} / 1'
    if "area" in result:
        item["details"].append(f'Model mask: {result["area"]} pixels on the 80 x 80 grid.')
    if "threshold" in result:
        item["details"].append(f'Experimental cutoff: {result["threshold"]:.3f}.')
    if result.get("contributions"):
        top=sorted(result["contributions"].items(),key=lambda pair:-abs(pair[1]))[:3]
        item["details"].append("Largest log-odds terms: "+", ".join(f"{k} {v:+.3f}" for k,v in top))
    return item

