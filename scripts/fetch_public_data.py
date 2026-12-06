"""Download public symptom-disease dataset CSVs into data/raw/ with fallback mirrors."""

from pathlib import Path
import sys
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

FILES_SPEC = [
    {
        "filename": "Training.csv",
        "required": True,
        "urls": [
            "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/Data/Training.csv",
            "https://raw.githubusercontent.com/ItachiUchiha3010/Disease-prediction-using-Machine-Learning/master/Training.csv",
            "https://raw.githubusercontent.com/GlobalArtInc/Disease-prediction-using-Machine-Learning/master/Training.csv",
        ],
    },
    {
        "filename": "Testing.csv",
        "required": True,
        "urls": [
            "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/Data/Testing.csv",
            "https://raw.githubusercontent.com/ItachiUchiha3010/Disease-prediction-using-Machine-Learning/master/Testing.csv",
            "https://raw.githubusercontent.com/GlobalArtInc/Disease-prediction-using-Machine-Learning/master/Testing.csv",
        ],
    },
    {
        "filename": "symptom_Description.csv",
        "required": False,
        "urls": [
            "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/MasterData/symptom_Description.csv",
            "https://raw.githubusercontent.com/itachi9604/Disease-Symptom-dataset/master/symptom_Description.csv",
        ],
    },
    {
        "filename": "symptom_precaution.csv",
        "required": False,
        "urls": [
            "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/MasterData/symptom_precaution.csv",
            "https://raw.githubusercontent.com/itachi9604/Disease-Symptom-dataset/master/symptom_precaution.csv",
        ],
    },
    {
        "filename": "symptom_severity.csv",
        "required": False,
        "urls": [
            "https://raw.githubusercontent.com/itachi9604/healthcare-chatbot/master/MasterData/symptom_severity.csv",
            "https://raw.githubusercontent.com/itachi9604/Disease-Symptom-dataset/master/Symptom-severity.csv",
        ],
    },
]


def download_file(urls: list[str], dest: Path, timeout: int = 30) -> tuple[bool, str]:
    """Try each URL in order until one downloads a valid non-empty CSV."""
    last_err = ""
    for url in urls:
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.content) > 100:
                text_head = resp.content[:300].decode("utf-8", errors="ignore").strip()
                if "," in text_head and not text_head.lower().startswith("<!doctype html"):
                    dest.write_bytes(resp.content)
                    return True, url
                last_err = f"Invalid CSV content from {url}"
            else:
                last_err = f"HTTP {resp.status_code} from {url}"
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc} ({url})"
    return False, last_err


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_required_ok = True

    for spec in FILES_SPEC:
        dest = RAW_DIR / spec["filename"]
        ok, info = download_file(spec["urls"], dest)
        if ok:
            first_line = dest.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            col_count = len(first_line.split(","))
            print(f"[OK] {spec['filename']} ({dest.stat().st_size:,} bytes, ~{col_count} cols) <- {info}")
        else:
            if spec["required"]:
                print(f"[ERROR] Required file {spec['filename']} failed: {info}", file=sys.stderr)
                all_required_ok = False
            else:
                print(f"[WARN] Optional file {spec['filename']} unavailable ({info}); will use built-in fallback defaults.")

    if not all_required_ok:
        return 1
    print(f"\nPublic dataset download complete in {RAW_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
