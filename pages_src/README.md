# Static MedPredict demo

Published by GitHub Pages from main /docs. No cloud project, credentials, paid compute or external inference API. Use a current browser with DecompressionStream and Web Crypto support. Only fictional data and bundled research examples are appropriate. GitHub serves site assets and may log request metadata. The demo never sends user inputs to a server. Case summaries use tab session storage and can be printed to PDF.

From the repository root in the trusted local Python environment described in screening/README.md run:

~~~sh
python pages_src/build.py
python -m http.server 8090 --directory docs --bind 127.0.0.1
~~~

Open http://127.0.0.1:8090/ and test before committing docs and source changes to main. Rebuild after changing templates, models or metadata. The --quick flag skips exporting the symptom model and requires an existing ranking.bin and symptoms.json. Never load an untrusted joblib file. Deployment uses the generated files only. No Python executes on the host.

The build renders Flask pages, emits relative asset links, packages model parameters, and folds batch normalization into convolutions. Browser JS computes linear scores, ECG and EEG features, CNN activations and U-Net masks. The compressed voting ensemble evaluates binary symptom selections. The simplified public symptom page excludes free text, triage and treatment advice. No patient-specific recommendations. Print / Save PDF requires the browser print dialog. Review screening/README.md for dataset licenses, limitations and study populations. The MRI and skin materials carry noncommercial restrictions.

Public repository Pages hosting is subject to GitHub usage limits. Disable Pages in repository Settings to remove the live site. No Google Cloud resources are needed.
