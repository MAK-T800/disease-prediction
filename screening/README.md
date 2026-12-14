# MedPredict | Research lab for India

For students and researchers working with fictional or de-identified records on one CPU. Screening aid, not a diagnosis. No clinical decisions, real patient intake or public hosting. Implemented tasks include UCI heart disease, UCI chronic kidney disease and NHANES elevated HbA1c and low hemoglobin. ECG, EEG, pediatric chest X-ray and dermoscopy experiments are also available. Brain MRI segmentation and selected pediatric, maternal and geriatric tasks are implemented. Other tasks below are proposals.

## Unified case dashboard

Keep screening/ beside the original app.py, ml/, templates/, static/, models/ and data/processed/ folders. Start screening/server.py once and visit [the dashboard](http://127.0.0.1:5050/). All 13 tools are on this port, including [the original 66-condition explorer](http://127.0.0.1:5050/symptoms). The original standalone app.py remains available separately on port 5000.

1. Start with a generated case ID. Leave unknowns blank. Enter age, recorded sex, pregnancy and diabetes status, select available input types and save. No patient names or contact details.
2. Suggestions match the saved profile, study population and available data using explicit rules. These are tool matches only. They do not establish medical need. Other tools remain accessible for example exploration. Module-specific checks still apply. A saved emergency symptom result pauses suggestions for that case.
3. Open a tool, review prefilled fields, complete inputs and run the experiment. Add the result using the top bar. Results remain separate. A replacement requires confirmation. An age, sex, pregnancy or diabetes mismatch blocks adding the result when both values are known. Example inputs and symptom presets are kept as examples, including edits to those presets. Reset the form before entering an independent case.
4. The Case report tab shows selected summaries, timestamps, model limitations, strongest tabular or signal contributions, symptom rankings or MRI mask size as applicable. Download a PDF before closing the tab. No PDF is saved by the server. The report contains derived values and may contain sensitive information. Store and delete downloaded files separately. The report is assembled from local browser data and is not authenticated or tamper-proof.
5. Use New case to keep cases separate. Editing demographic values after saving case results offers to create a new case. Use the case switcher to return. Delete removes the current case from this tab. Browser session storage can survive reloads and may be restored with a browser session. Other tabs do not synchronize. No server-side case database, user accounts or clinical audit trail. Never paste identifying information or use this development server for actual care.

The earlier symptom predictor uses synthetic data with overlap between training and test sets. Its model weights and rankings are illustrative. Never combine scores across endpoints or rely on this report for treatment decisions.

## Run in Windows PowerShell

From the screening subfolder in the extracted package or D:\Disease Prediction\screening, using Python 3.13.

~~~powershell
$py = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m unittest -v
& .\.venv\Scripts\python.exe server.py
~~~

Open [the lab](http://127.0.0.1:5050), load the fictional example and calculate. Change chest pain to Yes and confirm the score disappears. Stop with Ctrl+C. The supplied model files run offline after dependency installation. To reproduce training, run `& .\.venv\Scripts\python.exe cardiac.py` before starting the server. This fetches a hash-checked UCI archive if absent and replaces cardiac-v1.json. Save a separate version before changing features. Update the template's cohort text and tests for any new report.

## Brain MRI and life-stage studies

These four experiments run offline with the supplied model files. They share the existing emergency questions and exclude unsupported inputs. A negative score never establishes safety. None has been validated for patient care in India.

### Brain MRI

Open [MRI](http://127.0.0.1:5050/mri), use a held-out example and answer both questions. Compare the amber prediction with the teal manual reference. Download an 80 × 80 binary PNG mask in model coordinates. White is a predicted abnormal pixel. The reference is never a model input. Examples are the first eligible empty reference, the largest marked area and a mid-sized marked area chosen by reference size. No manual comparison is available for uploads.

Use only a de-identified, skull-stripped, square axial FLAIR image, 80–4096 pixels per side, opaque grayscale PNG or JPEG up to 8 MB. Remove burned-in identifiers. The browser resizes to 80 × 80 and sends pixels to localhost. DICOM, other MRI sequences, unprocessed volumes, physical measurements, grading and automatic modality verification are unsupported. POST /api/mri/predict accepts pixels (6,400 row-major integers 0–255), modality "axial-flair", chest_pain and stroke_signs (booleans). GET /api/mri/model includes split membership, archive checksum and evaluation. The separate detector score and mask can disagree. A mismatch or proximity within 0.08 of the slice threshold gives an illustrative uncertainty flag.

**What the model learned.** The [Buda LGG study collection](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) contains manually marked FLAIR abnormalities in 110 people with lower-grade glioma. Empty slices are from the same kind of patients. These data cannot test whether a patient has a brain tumor. The mask targets abnormal FLAIR signal and does not establish a tumor boundary. No healthy-control, external hospital, age-specific or prospective validation.

The pipeline reads a single copy of the archive's kaggle_3m directory. It selects the middle FLAIR channel, resizes input with bilinear interpolation and labels with nearest neighbor, and scales intensity by the slice's 99th percentile. A compact 2-D U-Net uses binary cross-entropy and soft Dice loss. Patient split seed 28 yields 77 training, 11 validation and 22 test patients with 2,638, 372 and 919 slices. Training oversamples positive slices. Select the best of nine epochs by validation mean Dice on marked slices. The binary mask uses a 0.50 pixel threshold. The mean of the top 16 pixel scores gives a slice detection score. Choose the slice threshold (0.9322) by validation sensitivity plus specificity minus one.

|Held-out test group|Slices|AUROC|Sensitivity|Specificity|Mean positive-slice Dice|
|---|---:|---:|---:|---:|---:|
|All|919|0.923|89.3%|79.2%|0.645|
|Passed contrast checks|871|0.924|89.3%|78.8%|0.645|

48 rejected slices had empty reference masks. Among accepted slices the detector missed 32 of 300 marked slices and flagged 121 of 571 empty slices. The lower pixel threshold produced nonempty masks on 258 of the 571 empty slices. Median Dice on marked slices was 0.754. Mean Dice averaged first within each patient with positive slices was 0.629. Adjacent slices are correlated. No independent patient-level diagnostic accuracy follows from these results.

**Attribution.** Mateusz Buda, Ashirbani Saha and Maciej A. Mazurowski (2019), Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm, Computers in Biology and Medicine. Source TCIA / TCGA-LGG via the [LGG Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation). MRI examples, transformed masks and the distributed MRI model are provided for noncommercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Retain attribution and share adapted materials under the same terms.

### Three independent life-stage models

Each page includes a fictional example. Its POST endpoint is /api/{page}/predict. Include chest_pain and stroke_signs as booleans. See /api/{page}/model for bounds, source hashes, model coefficients, subgroup sizes and metrics. Recorded sex is 0 female, 1 male. Unknown, nonnumeric, out-of-range or incompatible inputs abstain. The training bounds are data coverage limits. Each model uses separately standardized logistic regression, with signed contributions relative to training means. Uncertainty is illustrative within the smaller of 0.05 or half the cutoff.

|Page and population|Predictors and label|Evaluation|AUROC|Sensitivity|Specificity|
|---|---|---|---:|---:|---:|
|[Pediatric](http://127.0.0.1:5050/pediatric) ages 5–11|age, sex, mcv (fL), rdw (%). Screen for low hemoglobin.|1,156 train, 955 later survey records|0.818|75.8%|76.9%|
|[Maternal](http://127.0.0.1:5050/maternal) ages 18–45|pregnant=1 required. age, systolic and diastolic BP (mmHg), glucose (mmol/L). Reproduce high vs low/mid label.|258 distinct profile-label rows, grouped five-fold|0.877|43.9%|97.4%|
|[Geriatric](http://127.0.0.1:5050/geriatric) ages 65–79|age, sex, bmi (kg/m²), hypertension and diabetes (0 no, 1 yes). Estimate reported walking difficulty.|693 train, 712 later survey records|0.676|59.7%|65.0%|

- Pediatric and geriatric studies use complete US [NHANES](https://wwwn.cdc.gov/nchs/nhanes/Default.aspx) records from 2015–16 for fitting and 2017–18 for testing. Exclude two pediatric and three geriatric test records outside training limits. Use MEC weights for modeling and evaluation, with unweighted counts. Cutoffs are the respective weighted training prevalences (0.0208 and 0.1911). No survey-design confidence intervals. Subgroup reports by age, recorded sex and RIDRETH3 are exploratory.
- Pediatric uses the [WHO 2024 cutoff](https://www.ncbi.nlm.nih.gov/books/NBK602185/table/ch5.tab2/) below 11.5 g/dL on unadjusted [CBC hemoglobin](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.htm). Only 37 positives in the test cycle. Weighted positive predictive value was 9.2%. Use the actual measurement for review. No iron-deficiency diagnosis, newborn or adolescent model.
- Maternal uses [Ahmed, UCI Maternal Health Risk](https://doi.org/10.24432/C5DP5D), Bangladesh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Filter to the adult range and systolic greater than diastolic. Collapse repeated predictor and binary label combinations. Keep all 253 identical-input groups intact across folds, including five conflicting profiles. Refit on the full cohort. At 0.50 the model missed 37 of 66 high-risk labels. No patient IDs, trimester, standardized glucose timing or outcome follow-up. It does not establish preeclampsia, gestational diabetes, mortality or delivery risk.
- Geriatric uses [PFQ061B](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PFQ_J.htm) responses 2–4 versus 1 for difficulty walking a quarter mile. Exclude nonparticipation, unknown and borderline diabetes responses. Ask the person directly when possible. No inference about falls, dementia, frailty or ages 80+.

### Rebuilding

Run from the screening folder after installing requirements. Preserve versioned files before retraining. Restart Flask afterward.

~~~powershell
& .\.venv\Scripts\python.exe stages.py pediatric maternal geriatric
& .\.venv\Scripts\python.exe train_mri.py
~~~

The stages can also train one at a time. MRI training retrieves approximately 749 MB from Kaggle via resumable byte ranges and needs extra space for temporary blocks and the cached slices. Raw study archives are excluded from the distribution. The inference server uses only the packaged weights, examples and JSON.

## CPU image classification

Open [Chest X-ray](http://127.0.0.1:5050/xray) or [Skin lesions](http://127.0.0.1:5050/skin). Select a public test example and answer the emergency questions for the fictional case. Calculate to see the model input and activation map. The selected example title is its reference label. A model can disagree.

For local work, use de-identified opaque PNG or JPEG images only (64 pixels or more per side, up to 8 MB and 16 megapixels). Remove burned-in annotations before import. The browser crops the X-ray to a centered square and converts to grayscale. Dermoscopy uses the full frame in RGB. Both are resized to 64 × 64. The server receives numeric pixels without the filename or original metadata. Cases are not saved. The software checks contrast and basic format, but cannot verify modality, anatomy, age or suitability. No DICOM, adult films, phone photos or live patient use.

POST /api/xray/predict or /api/skin/predict with a JSON object containing chest_pain and stroke_signs as booleans, modality as "pediatric frontal chest radiograph" or "color dermoscopy" respectively, and pixels as a flat row-major array of 4,096 grayscale or 12,288 interleaved RGB integers in [0,255]. GET each /model endpoint for the report. The /image/<label> endpoints serve the first eligible test example of each displayed class. The bundled examples are part of the test set and cannot provide additional validation.

### Training and interpretation

~~~powershell
& .\.venv\Scripts\python.exe train_vision.py xray
& .\.venv\Scripts\python.exe train_vision.py skin
~~~

The training script checks the official 64-pixel NPZ digests, downloads missing data and verifies correction metadata. It writes separate weights, reports and PNG examples. Restart the server after training. Each model is a four-block convolutional network trained from scratch on CPU with AdamW, horizontal flips and, for dermoscopy, quarter turns. Select the best validation AUROC over 12 epochs. Choose the cutoff maximizing validation sensitivity plus specificity minus one. The illustrative uncertainty flag covers scores within 0.08 of that cutoff. Scores are uncalibrated. Test metrics count all retained images including uncertain results.

The signed 8 × 8 class activation map is the weighted sum of the final feature channels. Its spatial mean plus the classifier bias gives the logit. The UI overlays positive values in amber relative to the largest positive value for that image. Map cells can reflect artifacts or image borders. No region annotations were used and the map cannot segment or locate disease.

|Experiment|Training|Validation|Test|AUROC|Sensitivity|Specificity|
|---|---:|---:|---:|---:|---:|---:|
|Pneumonia vs normal|4,690|516|621|0.944|97.2%|69.7%|
|Melanoma or basal cell carcinoma vs selected benign lesions|7,940|554|1,192|0.923|89.5%|81.5%|

- Pediatric PneumoniaMNIST uses the supplied partitions with exact pixel duplicate removal in train, validation, test order (18, 8, 3 excluded). The model missed 11 of 387 pneumonia images and flagged 71 of 234 normal images. Other chest pathology is outside this task.
- DermaMNIST uses the [corrected HAM10000 metadata](https://github.com/kakumarabhishek/Corrected-Skin-Image-Datasets/tree/main/DermaMNIST/DermaMNIST_Analysis) following the [published leakage analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11787307/). Link original array indices to image IDs. Verify diagnosis labels and disjoint lesion IDs, then apply corrected partitions. Exclude mixed actinic keratosis and intraepithelial carcinoma (class 0). Remove two exact duplicate training images. Classes 1 and 4 are positive. Controls are benign keratosis-like lesions, dermatofibromas, melanocytic nevi and vascular lesions. The model flagged 63/70 melanoma and 39/44 basal cell carcinoma images, with 199 false flags in 1,078 controls. It does not identify the subtype or assess other cancers.
- Neither experiment establishes patient independence, calibration in routine care, performance by age, sex or skin tone, or transfer to India. No independent hospital evaluation. The 64-pixel resolution discards fine detail. No clinical use.

### Attribution

Benchmark images, including the PNG conversions, come from [Yang et al., MedMNIST v2](https://medmnist.com/) via [Zenodo](https://zenodo.org/records/10519652). PneumoniaMNIST derives from Kermany et al. and is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DermaMNIST derives from Tschandl et al., HAM10000, and is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the skin examples and experiment noncommercial. Retain attribution and review underlying terms before redistribution.

## ECG and EEG research lab

Open [ECG](http://127.0.0.1:5050/ecg) or [EEG](http://127.0.0.1:5050/eeg). Choose a public reference segment, answer the two emergency questions for the fictional case and calculate. The canvas scales each trace independently. Select another example to compare. No live monitoring, disease diagnosis or automatic emergency detection. A low score cannot establish safety.

### CSV import

Provide only de-identified numeric CSVs. The first line is the exact header, followed by one time sample per line with no time column. The browser sends numeric values to localhost. The app stores no submitted cases. The browser assumes the specified physical units, montage and sampling rate. It cannot infer or correct them from values. Do not use unverified recordings.

|Page|Header|Shape and acquisition|
|---|---|---|
|ECG|MLII|216 rows of mV at 360 Hz, annotated beat at numeric row 109, 0.6 seconds total|
|EEG|FP1-F7,F7-T7,T7-P7,P7-O1,FP2-F8,F8-T8,T8-P8,P8-O2|1,024 rows of microvolts at 256 Hz, four seconds, eight ordered bipolar channels|

For a working file, use the matching CSV in examples/. JSON clients can GET /api/ecg/examples or /api/eeg/examples. Pick key 0 (normal beat or background) or 1 (ventricular beat or seizure). Remove source, add boolean chest_pain and stroke_signs, then POST to /api/ecg/predict or /api/eeg/predict. Samples in JSON are channel-major. Send hz, channels and unit (mV or uV) as in the example. GET each module's /model route for coefficients, training subjects, test subjects and results. Requests are limited to 512 KiB. Versioned artifacts run offline. No patient identifiers.

### Reproduce with Python 3.13

Install requirements.txt in the virtual environment as shown above. Run from the screening folder.

~~~powershell
& .\.venv\Scripts\python.exe signal_data.py
& .\.venv\Scripts\python.exe train_signals.py ecg
& .\.venv\Scripts\python.exe train_signals.py eeg
~~~

The download step is optional. Training fetches missing PhysioNet files and EEG byte ranges automatically. Use Windows Python with HTTPS and HTTP Range access. Raw caches are under data/signals and excluded from the package. Retraining writes model and example JSON files. Source record lists and split membership are fixed in signal_data.py and train_signals.py. Update the UI warnings and sample CSVs when changing datasets or models.

### Study design

Both models use standardized features and regularized logistic regression. Scaling and fitting use training subjects only. Contributions add to the intercept to give log-odds. Scores are uncalibrated experimental outputs. The 0.50 comparison threshold and 0.35–0.65 uncertainty region are illustrative. Metrics pool all quality-accepted test segments including uncertain ones. Adjacent segments share subjects and are correlated. No Indian validation, demographic adjustment, subgroup fairness assurance or support for extrapolation across ages.

**ECG** uses a selected subset of 22 MIT-BIH records. WFDB reads the first MLII channel and N or V reference annotations. The first 108 samples precede the annotated beat. Other labels and incomplete boundary windows are omitted. Amplitude and beat-position checks rejected 80 segments overall. Features include polarity, slope, width, energy and recovery. Train on 38,186 beats from 16 records. Evaluate 13,719 beats from six different people. AUROC 0.990, sensitivity 79.4%, specificity 99.98%. The model missed 397 of 1,929 V beats and flagged two normal beats. Annotations supply beat location. This experiment cannot identify other arrhythmias, analyze an arbitrary continuous trace or replace a full ECG interpretation.

**EEG** uses CHB-MIT cases 01–12, training on 01–08 and evaluating 09–12. For each case take up to two single-seizure files with at least 180 seconds before onset and 12 seconds of seizure. Exclude chb12_28 because of incompatible channels. Read EDF calibration and the first matching channel names in the selected montage. Extract nonoverlapping four-second windows from 180 to 60 seconds before onset and from onset through up to the first minute of each seizure. Discard partial windows. Basic amplitude checks removed 44 windows overall. Features include amplitude, line length, spectral entropy and relative band power from 1–45 Hz, aggregated across channels. Train on 610 windows and evaluate 264. AUROC 0.772, sensitivity 68.5%, specificity 75.2%. Detected 37 of 54 seizure windows and flagged 52 of 210 background windows. All nine seizure windows for case 12 were missed. Sampling near annotated events precludes estimates of false alarms per hour, event detection delay or prevalence. Use full recordings and a larger independent cohort for future work.

### Signal data attribution

These models and transformed excerpts contain information from the following PhysioNet databases made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Retain attribution when redistributing.

- Moody G and Mark R (2005). [MIT-BIH Arrhythmia Database v1.0.0](https://doi.org/10.13026/C2F305).
- Guttag J (2010). [CHB-MIT Scalp EEG Database v1.0.0](https://doi.org/10.13026/C2K01R).
- Goldberger AL et al. (2000). [PhysioBank, PhysioToolkit, and PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215). Circulation 101, e215–e220.

## Anemia module v1

Open [Anemia](http://127.0.0.1:5050/anemia) and load the fictional example. POST /api/anemia/predict accepts the following JSON. GET /api/anemia/model returns bounds, model coefficients, source hashes and subgroup results.

~~~json
{"age":32,"sex":0,"pregnant":0,"iron":12,"mcv":84,"rdw":14,"chest_pain":false,"stroke_signs":false}
~~~

The study covers nonpregnant adults aged 20–44, the range in which [NHANES releases female pregnancy status](https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/datafiles/DEMO_J.htm). Sex is coded 0 female and 1 male in this API. Pregnancy must be explicitly excluded (0). Iron is previous-day food and drink iron in mg, excluding supplements. MCV is mean cell volume in fL and RDW is red cell distribution width in percent. Numeric limits follow the training data. Unknown and out-of-range values abstain.

The endpoint uses the [WHO 2024 adult thresholds](https://www.ncbi.nlm.nih.gov/books/NBK602185/table/ch5.tab2/) on unadjusted hemoglobin below 12 g/dL for nonpregnant women or 13 g/dL for men. No altitude or smoking adjustments. This is an exploratory same-visit label. It cannot identify iron deficiency, establish cause or forecast future anemia. MCV and RDW come from the same [CBC](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.htm) that normally provides measured hemoglobin. Prefer the measurement whenever available.

Rebuild with the environment's Python and anemia.py. The script downloads US NHANES DEMO, CBC and [DR1TOT](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DR1TOT_J.htm) files and verifies hashes against the supplied artifact. It joins by SEQN within each cycle, requires reliable dietary recall and uses day-one dietary weights WTDRD1. One day does not capture habitual intake. Counts are unweighted. Performance estimates are weighted without survey-design confidence intervals.

Train 2015–16 on 1,912 complete cases out of 2,264 eligible. Test 2017–18 on 1,630 of 1,951 eligible after excluding 312 incomplete/unusable and nine outside training bounds. There were 127 low-hemoglobin records. Select a 0.03513 experimental score cutoff targeting 85% sensitivity in five training-only folds. Refit weighted logistic regression on the full development sample. The UI marks scores within 0.02 of this cutoff uncertain as a demonstration only. The threshold and band have no clinical validation.

|Later cycle metric|Weighted estimate|
|---|---:|
|AUROC, all inputs|0.9210|
|AUROC, no dietary iron|0.9206|
|AUROC, no CBC inputs|0.7502|
|Sensitivity / specificity|93.4% / 70.7%|
|Positive predictive value|14.3%|
|Mean score / observed prevalence|6.88% / 4.99%|
|Brier score|0.0275|

Most flags were false alarms. Weighted sensitivity was 51.1% for men (10 positive records) and 96.9% for women (117 positive records). Female specificity was only 45.3%. Inspect age, sex and RIDRETH3 audit groups before interpreting performance. Small samples, selection effects and calibration gaps limit transfer. No Indian, pediatric or pregnancy validation.

## Kidney module v1

Open [Kidney disease](http://127.0.0.1:5050/ckd) or POST this fictional example to /api/ckd/predict. GET /api/ckd/model returns training bounds, coefficients, grouped folds and age results.

~~~json
{"age":52,"creatinine":1.1,"urea":38,"chest_pain":false,"stroke_signs":false}
~~~

Age in whole years 19–90, serum creatinine 0.4–76 mg/dL and blood urea 10–391 mg/dL. These are observed bounds only. Never substitute BUN or other units. Numeric inputs cannot detect unit mistakes. This experiment reproduces a recorded label. It cannot confirm [chronicity](https://www.kidney.org/kidney-topics/chronic-kidney-disease-ckd), stage disease, estimate future decline or calculate eGFR. Sex, ethnicity, repeated measurements and patient identifiers are unavailable.

Source [Rubini, Soundarapandian and Eswaran, UCI Chronic Kidney Disease (2015)](https://doi.org/10.24432/C5G020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rebuild using the environment's Python with ckd.py on Windows with built-in bsdtar for RAR extraction. The script checks the UCI archive digest, removes two trailing separators and one extra empty field, and filters 400 rows from one Tamil Nadu hospital. Nine lack age, 19 are minors and 21 more lack required comparison fields. Complete cases may be biased.

Five-fold internal cross-validation groups identical ages together across all comparisons. This also holds identical input vectors in the same fold. Fit scaling and logistic regression inside each training fold. Evaluate all held-out rows including boundary cases and uncertain scores. Refit the shipped model on all 351 cases. Grouping does not prove patient independence.

|Features including age|AUROC|Sensitivity at 0.50|Specificity at 0.50|
|---|---:|---:|---:|
|Creatinine and blood urea (served)|0.896|83.1%|81.9%|
|Diabetes and hypertension history|0.904|77.9%|100%|
|Labs and history|0.945|85.0%|100%|

After inspecting the data we excluded both histories from serving because all 138 controls lacked both. Lab values may also overlap with original label criteria. Internal performance is exploratory. At the illustrative threshold, 177 of 213 positives and 113 of 138 negatives were correctly classified. Brier score 0.128. Under age 40 only 6 of 16 positives were identified. At ages 65+ only 3 of 19 negatives were correctly excluded. The 0.35–0.65 uncertainty band is illustrative. Independent hospital validation is required before considering any clinical study.

## Diabetes module v1

Open [Diabetes screening](http://127.0.0.1:5050/diabetes). Use the sample or POST to /api/diabetes/predict with the following fictional case.

~~~json
{"age":48,"sex":0,"bmi":27,"waist":91,"bp":126,"hypertension":0,"diagnosed":0,"pregnant":0,"chest_pain":false,"stroke_signs":false}
~~~

Sex uses 0 female and 1 male as recorded. BMI uses kg/m², waist cm, BP the average of the first two systolic readings in mmHg. Hypertension indicates having ever been told of high BP (0 no, 1 yes). Prior diagnosed diabetes outside pregnancy and current pregnancy must both be absent (0). Unknown status abstains. Ages 20–79. Limits in GET /api/diabetes/model describe the training sample only.

The endpoint is [HbA1c](https://www.cdc.gov/diabetes/diabetes-testing/prediabetes-a1c-test.html) ≥5.7% on a single exam, combining all values at or above the cut. No diagnosis, subtype, future incidence or Indian population probability can be inferred. Anemia and other factors can affect the lab result.

Retrain with the environment's Python and diabetes.py. First run fetches CDC NHANES DEMO, BMX, BPX, BPQ, DIQ and [GHB](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.htm) for each cycle. SHA256 hashes are in diabetes-v1.json. Tables join by SEQN within cycle. DIQ010 codes 2 and 3 include people reporting borderline results. [RIDEXPRG](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm) confirms nonpregnancy for women 20–44 only. Pregnancy outside that range cannot be reliably excluded from public data. No lab or race variable enters the model.

2015–16 had 4,421 eligible, 3,703 complete. 2017–18 had 4,235 eligible, 3,296 complete and 3,291 in training ranges with 1,148 positives. Counts are unweighted. Logistic fitting, scaling and evaluation use [MEC weights](https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx). Complete-case exclusions may bias results. These are point estimates without survey-design confidence intervals. Group reports include age, sex and RIDRETH3 survey codes for auditing only.

Weighted AUROC 0.741 vs age-only 0.711. Brier 0.170. Mean score 26.3% vs measured prevalence 26.6%. At 0.50 sensitivity was 25.5% overall and 1.7% for ages 20–39. Specificity overall was 92.3%. After viewing this result we explored a threshold targeting 85% sensitivity in five-fold training-only out-of-fold scores. At 0.178 the later cycle gave 84.0% sensitivity and 49.9% specificity. This exploratory comparison needs fresh validation. The UI shows scores with a demonstration uncertainty band of 0.35–0.65. Neither cutoff triggers clinical decisions.

## What the first experiment teaches

[Janosi, Steinbrunn, Pfisterer and Detrano, UCI Heart Disease](https://doi.org/10.24432/C52P4X), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived work selects four fields, converts original num > 0 to a positive label, standardizes and fits L2 logistic regression. No future horizon. The selected historic clinical populations do not establish general population risk in India.

Train on Cleveland (303). Evaluate on Hungary (294), excluding 24 incomplete records, three four-field matches with training and five additional out-of-range records. Matching values cannot establish patient identity. Coverage 262/294 (89.1%). Complete-case selection can bias results. No patient identifiers to verify independence.

|Held-out measure|Result|
|---|---:|
|AUROC / average precision|0.711 / 0.591|
|Sensitivity / specificity at 0.50|55/98 / 121/164|
|Brier score (lower is better)|0.206|
|Mean score / positive fraction|40.9% / 37.4%|

**Do not advance this model to clinical use.** Female sensitivity 1/12, male 54/86. Under 50 sensitivity 14/49, ages 50–64 38/46. Only three age 65+ records, all positive. Ethnicity unavailable. These small samples do not establish fairness. The evaluation threshold includes all eligible scores, even those flagged uncertain in the UI. The 0.35–0.65 band illustrates abstention and has no clinical basis. A score is a model estimate, never confidence in an individual's diagnosis. No validated confidence interval or clinical threshold exists.

POST /api/cardiac/predict expects JSON such as

~~~json
{"age":54,"sex":1,"bp":132,"chol":220,"chest_pain":false,"stroke_signs":false}
~~~

Training bounds are 29–77 whole years, 0 female or 1 male as recorded, resting systolic BP 94–200 mmHg and total cholesterol 126–564 mg/dL. These are data limits, not reference intervals. Unknown or incompatible sex coding must abstain. GET /api/cardiac/model returns the model, source hash and report. Contributions sum with the intercept to the log-odds. Apply the logistic function to recover the score. This is exact for this linear model and does not imply causation.

## Architecture and extension contract

1. Keep the existing Flask symptom app separate. Its synthetic rankings cannot serve as labels, priors or validation. Group identical feature vectors and source profiles before generating examples. Reserve independent clinical data for any external claims.
2. Use server-rendered Flask forms and vanilla JS. Select a task explicitly. Collect only its required observations. The shared form supports cardiac, kidney, diabetes and anemia tasks. For another task, add a sibling Python module with TITLE, FIELDS, ARTIFACT, train(), metrics() and predict(values), register in server.MODULES, supply a matching form and independent endpoint tests. Run training outside Flask. Load versioned JSON locally. Never average unrelated scores or force mutually exclusive diseases.
3. For each future task record endpoint, prediction time, horizon, population, exclusions, units, required fields, consent scope, label provenance, feature order, preprocessing, model hash, test cohort and release status. Return task/version, eligibility, score or abstention reason, explanation, uncertainty and action. Reject stale or incompatible schema versions.
4. Proposed shared intake stores age with unit, recorded sex and relevant anatomy/pregnancy separately, symptoms with onset and negation, vitals, labs with units/method/time, history, family history, medication and lifestyle. Keep unknown distinct from absent. Require manual confirmation of NLP extraction. Exclude downstream diagnoses, reports and treatment from predictors.
5. No case database in this demo. For reproducibility add SQLite tables datasets(id, licence, hash), runs(id, dataset_id, code_revision, split_hash), models(id, run_id, task, version, artifact_hash), metrics(model_id, subgroup, measure, n, value). Use encrypted local storage and opaque study IDs for approved later cohorts. Move to PostgreSQL only for concurrent users.
6. Future local ingestion should strip identifiers including DICOM metadata and burned-in text, check view, laterality, spacing and image quality, and tile whole slides. Keep X-ray, CT, MRI, ultrasound, mammography, dermoscopy, fundus and pathology pipelines separate. Check ECG/EEG leads, sampling rates, PPG motion and spirometry quality. Use offline feature extraction, frozen encoders and small CPU heads. Benchmark RAM and latency before enabling any upload. Only fixed-length numeric ECG/EEG windows are accepted in the signal lab. No notes or raw clinical files.

## Thirteen independent workstreams

Each row recommends a first endpoint, not comprehensive coverage. Repeated conditions share one endpoint owner and can appear in multiple menus. Verify licence, cohort, age coverage, labels and access before committing. Public catalogues can require registration, credentialing or data-use agreements. NHANES components vary by cycle. Do not join unrelated people across datasets.

For **every binary task** report AUROC, average precision, sensitivity, specificity, PPV, NPV, Brier score, reliability plot, calibration intercept/slope and coverage. Add the row-specific checks below. For future events use time-dependent metrics and account for censoring.

|Category and first task|Candidate data and inputs|CPU baseline and extra checks|
|---|---|---|
|Cardiovascular • recorded heart disease, then rhythm labels|[UCI](https://doi.org/10.24432/C52P4X) four fields above, [PTB-XL](https://physionet.org/content/ptb-xl/) ECG leads and intervals|Logistic regression, then multilabel boosted trees on ECG features. Macro F1 and per-rhythm recall|
|Neurological • pediatric seizure events|[CHB-MIT](https://physionet.org/content/chbmit/) EEG band power, channel entropy and windows|Boosted trees with event merging. False alarms/hour and detection delay, hold out children|
|Respiratory • radiographic opacity|[CheXpert](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) frontal film and view|Frozen image encoder plus logistic head. Compare uncertain-label policies and portable views. Opacity alone cannot establish pneumonia|
|Cancer • lesion classification and separate tumor masks|[ISIC](https://challenge.isic-archive.com/) dermoscopy and histology-confirmed labels where available, [BraTS-PEDs](https://www.cancerimagingarchive.net/collection/brats-peds/) MRI sequences and masks|Frozen features for benign/malignant classes. Pretrained 3D U-Net inference for supported MRI only. Malignant recall, Dice and HD95|
|Digestive/liver • recorded liver disease|[Indian Liver Patient Dataset](https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset) bilirubin, enzymes, albumin, age, sex|Penalized logistic vs boosted trees. Check missingness and specificity at fixed sensitivity|
|Kidney/urinary • recorded CKD|[UCI CKD](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) BP, history, urine, creatinine|Logistic with fold-wise imputation. Compare excluding label-defining tests and require longitudinal confirmation for new cohorts|
|Endocrine/metabolic • elevated HbA1c screening|[NHANES](https://wwwn.cdc.gov/nchs/nhanes/Default.aspx) age, BMI, waist, history and BP, hold out HbA1c and glucose|Survey-weighted logistic splines. Cycle holdout and missed positives per 1,000. Separate pregnancy and pediatric studies|
|Blood/immune • anemia screening|[India NFHS-5](https://dhsprogram.com/pubs/pdf/OF43/NFHS-5_India_and_State_Factsheet_Compendium_Phase-II.pdf) request microdata, age, diet, pregnancy, anthropometry, hold out hemoglobin|Weighted logistic. State holdout and age-specific recall. Anemia alone cannot label iron deficiency|
|Infectious/tropical • malaria test positivity|[DHS MIS](https://dhsprogram.com/pubs/pdf/MISM4/MIS_Standard_Manual_DHS8_EN_17May2024.pdf) eligible surveys with fever, season, age and test result|Weighted logistic vs boosting. Region/season transfer and rapid-test vs microscopy agreement|
|Musculoskeletal • knee OA progression|[OAI](https://data.nih.gov/research/resource/osteoarthritis-initiative-oai) baseline grade, pain, function, BMI and follow-up|Ordinal logistic. Weighted kappa and grade error. Group both knees by person|
|Eye, ENT and skin • hearing impairment|[NHANES](https://wwwn.cdc.gov/nchs/nhanes/Default.aspx) noise exposure, history, age and held-out audiometry|Logistic regression. Per-ear sensitivity, split by person. Separate fundus and skin tasks|
|Mental health • depressive symptom screen|[NHANES](https://wwwn.cdc.gov/nchs/nhanes/Default.aspx) eligible questionnaire cycles, sleep and history|Use validated questionnaire scoring as baseline. For prediction exclude items and proxies. Compare ordinal agreement against screen, require interview labels for diagnostic studies|
|Reproductive, maternal and pediatric • intrapartum signal study|[CTU-UHB](https://physionet.org/content/ctu-uhb-ctgdb/) fetal heart rate, contractions, held-out cord pH|Regression on variability and deceleration features. MAE and sensitivity at a prespecified endpoint. Never infer delivery decisions|

### Expansion backlog

- Cardiovascular and neurological work separates current MI/stroke alerts from future CAD/stroke risk. Add heart failure, AF and other arrhythmias, hypertension, cardiomyopathies, valve, congenital and rheumatic disease, PAD, aneurysm and DVT. Separate epilepsy diagnosis, Alzheimer’s and other dementias, Parkinson’s, MS, migraine, brain tumors, meningitis, encephalitis, cerebral palsy, ADHD, autism, ALS, neuropathy, TBI and hydrocephalus.
- Respiratory work includes spirometry for asthma/COPD, then pneumonia, TB, fibrosis/ILD, pulmonary embolism, pulmonary hypertension, sleep apnea, COVID and other infections, cystic fibrosis, infant bronchiolitis and pneumothorax.
- Oncology needs separate cohorts for lung, breast, cervix, ovary, endometrium, prostate, colorectal, gastric, esophageal, liver, pancreatic, renal, bladder, thyroid, oral/head and neck, melanoma, basal and squamous skin, brain, bone, leukemia, lymphoma, myeloma, neuroblastoma, Wilms and retinoblastoma. Require pathology and site-specific labels. Separate detection, histology, masks and staging. A clinician-reviewed staging tool should record staging system, edition, site, pathology and required spread findings, abstain on missing data and report stage confusion and weighted kappa. Never infer stage from mask size alone.
- Digestive and renal backlog covers GERD, ulcer, Crohn’s, ulcerative colitis, IBS, celiac, hepatitis A/B/C, fatty liver, cirrhosis, gallstones, pancreatitis, appendicitis, AKI, stones, UTI, glomerulonephritis, polycystic disease and BPH. Consider [credentialed MIMIC-IV](https://physionet.org/content/mimiciv/) for time-indexed inpatient AKI/sepsis only after access approval.
- Metabolic, blood and infection work separates type 1, type 2, gestational diabetes, prediabetes, thyroid hypo/hyperfunction, PCOS, Cushing’s, Addison’s, osteoporosis, obesity, metabolic syndrome, D/B12/iron deficiency and growth disorders. Add anemia subtypes, sickle cell, thalassemia, hemophilia, clotting, HIV, lupus, RA, other autoimmunity, allergies, sepsis, dengue, typhoid, cholera, chikungunya, influenza, STIs, measles, chickenpox and other vaccine-preventable infections.
- Mobility and sensory modules add gout, fracture, scoliosis, back/disc disease, juvenile arthritis, diabetic retinopathy, glaucoma, cataract, macular degeneration, sinusitis, tonsillitis, acne, eczema, psoriasis and fungal/bacterial skin disease.
- Mental and life-stage studies require distinct instruments for anxiety, bipolar disorder, schizophrenia, PTSD, OCD, eating and substance use disorders, insomnia and dementia. Separate preeclampsia, preterm birth, infertility, endometriosis, fibroids, menopause, neonatal jaundice, birth defects, developmental delay and childhood malnutrition.

## Validation and safety gates

- Before fitting, specify the prediction time and acceptable error tradeoffs with a clinical supervisor. Split by person, family where relevant, site and time before imputation, augmentation or calibration. Keep related images and windows together. Use grouped cross-validation for development, a separate calibration fold and a locked external Indian cohort. Report patient-bootstrap 95% intervals, raw counts and missingness. Repeated tuning on Hungary would consume its holdout status.
- For neonates capture hours of life and gestational age, for infants use months and corrected age where appropriate. For children and adolescents use validated growth references and puberty-aware cohorts. For adults separate pregnancy by gestational week. For older adults stratify 65–79 and 80+, review frailty, medications and multimorbidity. Use [WHO growth standards](https://www.who.int/tools/child-growth-standards/standards/length-height-for-age) and [CALIPER](https://caliperproject.ca/caliper/database/) as starting references subject to local verification.
- Store reference intervals by analyte, unit, assay, laboratory, age interval, applicable sex, pregnancy, source and version. Convert verified units before lookup. Abstain if unmatched or ambiguous. Fit age interactions or independent models where adequately powered. Estimate priors and recalibrate in the intended population. Do not extrapolate adult scores or use ethnicity as a biological correction.
- Audit sensitivity, calibration, coverage and false negatives by age, sex, ethnicity where ethically collected, region, language, site and intersections. Suppress small cells in shared reports. Do not infer ethnicity from names. Missing groups remain unvalidated. Block release for unexplained disparities, inadequate evidence or drift. Monitor by model version with rollback.
- Future trees should expose signed SHAP values against a training background. For CNNs display Grad-CAM alongside the original image and test localization against annotations and artifact perturbations. For signals highlight influential time windows. Every output should identify missing data, limitations and model version. Explanations cannot prove causality.
- Current emergency overrides cover only reported [chest pain](https://www.cdc.gov/heart-disease/about/heart-attack.html) and selected [stroke signs](https://www.cdc.gov/stroke/signs-symptoms/). Show [India 112](https://112.gov.in/) before scoring. Negative answers never imply safety. Before patient-facing use, obtain clinician-authored local protocols for other emergencies, pregnancy, pediatrics and mental health crises, test translations and escalation failures.

## Governance before expansion

As of December 2026, verify applicability with the institution and counsel. No compliance or clearance is claimed.

- India first. Check the [DPDP Rules](https://www.meity.gov.in/documents/act-and-policies/digital-personal-data-protection-rules-2025-gDOxUjMtQWa?pageTitle=Digital-Personal-Data-Protection-Rules-2025-2) and [phased commencement](https://www.meity.gov.in/documents/act-and-policies/enforcement-timeline-for-the-dpdp-act-2025-gDOxUjMtQWa?pageTitle=Enforcement-Timeline-for-the-DPDP-Act-2025.pdf) for each processing date. Assess identifiability, lawful purpose, notice, consent where required, parental authorization, deletion, grievances and breach response. Do not assume a research exemption. Obtain institutional ethics determination and data permissions. Keep linkage keys separate, encrypt storage, restrict access, audit without payloads and set retention limits. The demo has no authentication. Keep it on loopback.
- Before clinical claims, document intended use and review [CDSCO software classification](https://cdsco.gov.in/opencms/resources/UploadCDSCOWeb/2018/UploadPublic_NoticesFiles/Software.pdf) under India’s Medical Devices Rules. Determine class, licensing authority and evidence requirements per function. Plan quality management, risk controls, software lifecycle, usability, prospective validation, change control and vigilance before release.
- US expansion needs [HIPAA applicability and de-identification review](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html) for covered entities and business associates. Assess each function against [FDA CDS guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software) and determine whether a device pathway such as 510(k), De Novo or PMA applies.
- EU expansion requires an applicable [GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng/) Article 6 basis and Article 9 condition for personal health data, plus impact assessment where required. Review [MDCG software guidance](https://health.ec.europa.eu/system/files/2025-06/mdcg_2019_11_en.pdf), MDR vs IVDR qualification, applicable classification including MDR Rule 11 where relevant, conformity assessment and notified body involvement before CE marking.

## Suggested semester sequence

1. Weeks 1–2. Reproduce cardiac results, inspect subgroup failures and fix the legacy synthetic split in a separate experiment. Deliver a reproducible benchmark.
2. Weeks 3–6. Build non-lab HbA1c screening and CKD modules. Compare with simple rules, test label leakage and reserve independent Indian cohorts. Request NFHS access for anemia in parallel.
3. Weeks 7–10. Add an ECG rhythm task and India-specific anemia analysis if approved. Validate signal quality and age-specific exclusions. Add SQLite run tracking and module-specific forms.
4. Weeks 11–14. Pilot one frozen image model on a licensed subset. Demonstrate localization review, latency and memory use. Defer large-volume training and unsupported tasks.
5. Beyond the semester. Require specialty partners, independent cohorts, age-specific validation and regulatory review before any prospective clinical pilot. A failed gate leaves the module in research mode.
