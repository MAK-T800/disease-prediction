"""Build the static Vercel frontend into public/ from the Flask templates and static assets.

Run after any UI template/CSS/JS change:
    python scripts/build_vercel_ui.py

Vercel serves public/ (with cleanUrls: true) and routes /api/* via api/[...path].js
to the Flask backend hosted on Render or Railway (configured via BACKEND_URL).
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "screening"
OUT = ROOT / "public"

sys.path.insert(0, str(LAB))
from server import app, MODULES  # noqa: E402

CLOUD_STATUS_JS = """/* Non-intrusive backend connectivity indicator (handles Render/Railway cold starts gracefully) */
(function () {
  const pill = document.querySelector(".local");
  if (!pill) return;
  let settled = false;
  const slowTimer = setTimeout(() => {
    if (!settled) pill.textContent = "◌ Waking up API…";
  }, 1800);

  fetch("/api/health")
    .then(async (r) => {
      settled = true;
      clearTimeout(slowTimer);
      if (r.ok) {
        pill.textContent = "● Cloud API connected";
        return;
      }
      const data = await r.json().catch(() => ({}));
      pill.textContent = "⚠ API not configured";
      pill.style.color = "#fde68a";
      if (r.status === 503 && !document.getElementById("backendSetupNotice")) {
        const banner = document.createElement("div");
        banner.id = "backendSetupNotice";
        banner.className = "safety-strip";
        banner.style.background = "#fef2f2";
        banner.style.borderColor = "#fecaca";
        banner.style.color = "#991b1b";
        banner.innerHTML =
          "<span><b>Backend API URL not configured yet:</b> " +
          (data.message || "Set BACKEND_URL in Vercel Project Settings to your Render or Railway Flask URL.") +
          "</span>";
        const main = document.querySelector("main") || document.body;
        main.prepend(banner);
      }
    })
    .catch(() => {
      settled = true;
      clearTimeout(slowTimer);
      pill.textContent = "⚠ API unreachable";
      pill.style.color = "#fde68a";
    });
})();
"""


def transform_html(html: str) -> str:
    """Adapt rendered Flask HTML for Vercel static hosting while keeping all /api/* routes intact."""
    return (
        html.replace("Local research lab", "Connecting to API…")
        .replace("Check the local server.", "Backend API may be waking up — retry in a moment.")
        .replace("Check the server.", "Backend API may be waking up — retry in a moment.")
        .replace(
            "</body>",
            '<script src="/static/cloud-status.js"></script>\n</body>',
        )
    )


def build() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    client = app.test_client()

    # Render dashboard, symptom checker, and all 12 screening modules
    pages = ["index", "symptoms", *MODULES.keys()]
    for key in pages:
        route = "/" if key == "index" else f"/{key}"
        resp = client.get(route)
        assert resp.status_code == 200, f"Failed to render {route}: HTTP {resp.status_code}"
        (OUT / f"{key}.html").write_text(transform_html(resp.text), encoding="utf8")

    # Copy shared dashboard static assets (/static/*)
    static_out = OUT / "static"
    static_out.mkdir(parents=True, exist_ok=True)
    for filename in ("dashboard.css", "dashboard.js", "cases.js"):
        shutil.copyfile(LAB / "static" / filename, static_out / filename)
    (static_out / "cloud-status.js").write_text(CLOUD_STATUS_JS, encoding="utf8")

    # Copy symptom checker assets (/original/css/* and /original/js/*)
    (OUT / "original" / "css").mkdir(parents=True, exist_ok=True)
    (OUT / "original" / "js").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "static" / "css" / "styles.css", OUT / "original" / "css" / "styles.css")
    shutil.copyfile(ROOT / "static" / "js" / "app.js", OUT / "original" / "js" / "app.js")

    print(f"Vercel static frontend built successfully in {OUT} ({len(pages)} pages)")


if __name__ == "__main__":
    build()
