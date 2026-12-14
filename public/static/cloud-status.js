/* Non-intrusive backend connectivity indicator (handles Render/Railway cold starts gracefully) */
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
