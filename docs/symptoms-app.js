/* MedPredict ML interactive symptom picker, NLP extractor, and live differential dashboard */

const state = {
  symptoms: [],
  systems: [],
  presets: [],
  activeSystem: "All",
  searchQuery: "",
  selectedSlugs: new Set(),
  slugToItem: new Map(),
  hasRunOnce: false,
};

const CATEGORY_CLASS = {
  "Day-to-Day & Common": { badge: "cat-day", bar: "bar-day" },
  "Oncology (Cancer)": { badge: "cat-onco", bar: "bar-onco" },
  "Brain & Neurological": { badge: "cat-neuro", bar: "bar-neuro" },
  "Infectious & Tropical": { badge: "cat-inf", bar: "bar-inf" },
  "Chronic, Metabolic & Organ": { badge: "cat-chron", bar: "bar-chron" },
};

const URGENCY_LABELS = {
  emergency: "Emergency",
  urgent_specialist: "Urgent Specialist",
  schedule_doctor: "Schedule Doctor",
  routine_self_care: "Routine Care",
};

const SHORT_SYSTEM = {
  "Neurological & Head": "Head & Neuro",
  "Respiratory & Chest": "Chest & Lungs",
  "Digestive & Abdominal": "Stomach & Gut",
  "Skin, Breast & Lymphatic": "Skin & Nodes",
  "Musculoskeletal": "Muscles & Joints",
  "Systemic & General": "General",
  "Urinary & Reproductive": "Urinary",
  "Eyes, Ears, Nose & Throat": "Eyes & ENT",
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

let demoPreset = false;
let symptomVersion = 0;

async function initApp() {
  const [symResp, infoResp] = await Promise.all([
    MedAPI("/api/symptoms"),
    MedAPI("/api/model-info"),
  ]);
  const symData = await symResp.json();
  const modelInfo = await infoResp.json();

  state.symptoms = symData.symptoms || [];
  state.systems = ["All", ...(symData.systems || [])];
  state.presets = symData.presets || [];
  state.symptoms.forEach((s) => state.slugToItem.set(s.slug, s));

  renderPresets();
  renderSystemTabs();
  renderSymptomGrid();
  renderBenchmarks(modelInfo);
  bindEvents();
}

function renderPresets() {
  const container = document.getElementById("presetsContainer");
  container.innerHTML = "";
  state.presets.forEach((preset) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.textContent = preset.title.replace(/\s*\([^)]*\)/, "");
    btn.title = preset.title;
    btn.addEventListener("click", () => {
      demoPreset = true;
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.toggle("active", b === btn));
      state.selectedSlugs = new Set(preset.symptoms.filter((s) => state.slugToItem.has(s)));
      document.getElementById("freeTextInput").value = preset.text || "";
      document.getElementById("nlpFeedback").textContent = `Loaded "${preset.title}"`;
      document.getElementById("negatedTray").classList.add("hidden");
      renderSelectedChips();
      renderSymptomGrid();
      runPrediction();
    });
    container.appendChild(btn);
  });
}

function renderSystemTabs() {
  const tabsEl = document.getElementById("systemTabs");
  tabsEl.innerHTML = "";
  state.systems.forEach((sys) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "system-tab" + (state.activeSystem === sys ? " active" : "");
    btn.textContent = SHORT_SYSTEM[sys] || sys;
    btn.addEventListener("click", () => {
      state.activeSystem = sys;
      renderSystemTabs();
      renderSymptomGrid();
    });
    tabsEl.appendChild(btn);
  });
}

function renderSymptomGrid() {
  const grid = document.getElementById("symptomGrid");
  const q = state.searchQuery.trim().toLowerCase();

  const filtered = state.symptoms.filter((item) => {
    // When searching by text, search across ALL body systems so users never miss a symptom!
    const inSystem = q ? true : (state.activeSystem === "All" || item.system === state.activeSystem);
    if (!inSystem) return false;
    if (!q) return true;
    return (
      item.label.toLowerCase().includes(q) ||
      item.slug.replace(/_/g, " ").includes(q) ||
      item.system.toLowerCase().includes(q)
    );
  });

  if (filtered.length === 0) {
    grid.innerHTML = '<span class="empty-chips-hint">No matching symptoms found. Try describing it in the text box above.</span>';
    return;
  }

  grid.innerHTML = "";
  filtered.forEach((item) => {
    const pill = document.createElement("button");
    pill.type = "button";
    const isActive = state.selectedSlugs.has(item.slug);
    pill.className = "symptom-pill" + (isActive ? " active" : "");
    pill.textContent = (isActive ? "✓ " : "") + item.label;
    pill.title = `${item.system} (severity ${item.severity}/7)`;
    pill.addEventListener("click", () => toggleSymptom(item.slug));
    grid.appendChild(pill);
  });
}

function maybeLivePredict() {
  const live = document.getElementById("liveUpdateToggle")?.checked;
  if (!live) return;
  if (state.selectedSlugs.size > 0) {
    runPrediction();
  } else if (state.hasRunOnce) {
    document.getElementById("resultsContainer").classList.add("hidden");
    document.getElementById("emptyStateCard").classList.remove("hidden");
  }
}

function toggleSymptom(slug) {
  demoPreset = false;
  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
  if (state.selectedSlugs.has(slug)) {
    state.selectedSlugs.delete(slug);
  } else {
    state.selectedSlugs.add(slug);
  }
  renderSelectedChips();
  renderSymptomGrid();
  maybeLivePredict();
}

function renderSelectedChips() {
  symptomVersion++;
  window.CaseLab?.clear();
  const tray = document.getElementById("selectedChips");
  const countEl = document.getElementById("selectedCount");
  countEl.textContent = String(state.selectedSlugs.size);

  if (state.selectedSlugs.size === 0) {
    tray.innerHTML = '<span class="empty-chips-hint">Select symptoms below, type above, or pick a scenario.</span>';
    return;
  }

  tray.innerHTML = "";
  Array.from(state.selectedSlugs).forEach((slug) => {
    const item = state.slugToItem.get(slug);
    const chip = document.createElement("span");
    chip.className = "selected-chip";
    chip.innerHTML = `${escapeHtml(item ? item.label : slug)} <button type="button" aria-label="Remove">&times;</button>`;
    chip.querySelector("button").addEventListener("click", () => toggleSymptom(slug));
    tray.appendChild(chip);
  });
}

async function extractFromText() {
  const text = document.getElementById("freeTextInput").value.trim();
  const feedback = document.getElementById("nlpFeedback");
  const negTray = document.getElementById("negatedTray");

  if (!text) {
    feedback.textContent = "Type a short description above first.";
    return;
  }

  feedback.textContent = "Detecting…";
  const resp = await MedAPI("/api/extract-symptoms", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await resp.json();

  const matched = data.matched_symptoms || [];
  const negated = data.negated_symptoms || [];
  matched.forEach((m) => state.selectedSlugs.add(m.slug));

  feedback.textContent =
    matched.length > 0
      ? `✓ Added ${matched.length} symptom${matched.length > 1 ? "s" : ""} from text`
      : "No exact symptoms detected — pick pills below.";

  if (negated.length > 0) {
    negTray.innerHTML = `<strong>Excluded (negated):</strong> ${negated.map((n) => escapeHtml(n.label)).join(", ")}`;
    negTray.classList.remove("hidden");
  } else {
    negTray.classList.add("hidden");
  }

  renderSelectedChips();
  renderSymptomGrid();
  maybeLivePredict();
}

async function runPrediction() {
  const ticket = ++symptomVersion;
  window.CaseLab?.clear();
  const analyzeBtn = document.getElementById("analyzeBtn");
  const text = document.getElementById("freeTextInput").value.trim();
  const topK = Number(document.getElementById("topKSelect").value || 5);

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing…";

  try {
    const resp = await MedAPI("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        symptoms: Array.from(state.selectedSlugs),
        text,
        top_k: topK,
      }),
    });
    const data = await resp.json();

    if (ticket !== symptomVersion) return;
    if (!data.ok) {
      document.getElementById("nlpFeedback").textContent = data.error || "Please select or type at least one symptom.";
      return;
    }

    state.hasRunOnce = true;
    // Sync newly extracted symptoms into chips without re-triggering version invalidation loop
    let addedNew = false;
    (data.active_symptoms || []).forEach((s) => {
      if (!state.selectedSlugs.has(s.slug)) {
        state.selectedSlugs.add(s.slug);
        addedNew = true;
      }
    });
    if (addedNew) {
      const savedTicket = symptomVersion;
      renderSelectedChips();
      symptomVersion = savedTicket;
      renderSymptomGrid();
    }

    const negTray = document.getElementById("negatedTray");
    if (data.negated_from_text && data.negated_from_text.length > 0) {
      negTray.innerHTML = `<strong>Excluded (negated):</strong> ${data.negated_from_text
        .map((n) => escapeHtml(n.label))
        .join(", ")}`;
      negTray.classList.remove("hidden");
    }

    renderResults(data);
    window.CaseLab?.offer(data.summary, demoPreset);
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze Symptoms →";
  }
}

function renderResults(data) {
  document.getElementById("emptyStateCard").classList.add("hidden");
  document.getElementById("resultsContainer").classList.remove("hidden");

  // 1) Triage Banner + Inline Save-to-Report button
  const triage = data.triage;
  const triageEl = document.getElementById("triageBanner");
  triageEl.className = `card triage-banner level-${triage.level}`;

  const alertsHtml = (triage.red_flag_alerts || [])
    .map(
      (a) =>
        `<div class="alert-item"><strong>${escapeHtml(a.title)}:</strong> ${escapeHtml(a.detail)}</div>`
    )
    .join("");

  triageEl.innerHTML = `
    <div class="triage-top">
      <div>
        <span class="urgency-pill urgency-${escapeHtml(triage.level)}">
          ${escapeHtml(URGENCY_LABELS[triage.level] || triage.level)}
        </span>
        <h3 class="triage-title">${escapeHtml(triage.title)}</h3>
      </div>
      <div style="display:flex;align-items:center;gap:8px">
        <span id="caseNoteInline" class="small" style="font-weight:600;color:var(--teal)"></span>
        <button type="button" id="addCaseInline" class="btn btn-save-inline" hidden>Save to case report</button>
      </div>
    </div>
    <p class="small" style="margin:0;">${escapeHtml(triage.message)}</p>
    <div class="triage-meta-bar">
      <div class="triage-specialist">Recommended Specialist: ${escapeHtml(triage.recommended_specialist)}</div>
    </div>
    ${alertsHtml ? `<div class="alert-list">${alertsHtml}</div>` : ""}
  `;

  // 2) Category Distribution Bars
  const catBars = document.getElementById("categoryBars");
  catBars.innerHTML = (data.category_distribution || [])
    .map((row) => {
      const style = CATEGORY_CLASS[row.category] || { badge: "cat-chron", bar: "bar-chron" };
      const width = Math.max(0, Math.min(100, row.probability));
      return `
        <div class="cat-bar-row">
          <span><span class="cat-badge ${style.badge}">${escapeHtml(row.category)}</span></span>
          <div class="bar-track"><div class="bar-fill ${style.bar}" style="width:${width}%"></div></div>
          <strong>${row.probability.toFixed(1)}%</strong>
        </div>
      `;
    })
    .join("");

  // 3) Oncology & Neurological Screening Watch
  const watchCard = document.getElementById("specialistWatchCard");
  const watchList = document.getElementById("specialistWatchList");
  const watchItems = data.specialist_watch || [];
  if (watchItems.length > 0) {
    watchCard.classList.remove("hidden");
    watchList.innerHTML = watchItems
      .map((w) => {
        const cls = (CATEGORY_CLASS[w.category] || { badge: "cat-neuro" }).badge;
        return `
          <div class="watch-pill">
            <strong>${escapeHtml(w.disease)}</strong>
            <span class="cat-badge ${cls}">${escapeHtml(w.category)}</span>
            <span>${w.probability.toFixed(1)}%</span>
          </div>
        `;
      })
      .join("");
  } else {
    watchCard.classList.add("hidden");
  }

  // 4) Top-K Differential Cards (Rank #1 expanded, Rank #2+ compact with expandable precautions)
  const listEl = document.getElementById("predictionsList");
  listEl.innerHTML = "";
  (data.predictions || []).forEach((pred) => {
    const catStyle = CATEGORY_CLASS[pred.category] || { badge: "cat-chron" };
    const card = document.createElement("article");
    card.className = "pred-card" + (pred.rank === 1 ? " rank-1" : "");

    const matchedHtml = (pred.matched_symptoms || [])
      .map((m) => `<span class="match-tag">✓ ${escapeHtml(m.label)}</span>`)
      .join("");

    const missingHtml = (pred.missing_key_symptoms || [])
      .map(
        (m) =>
          `<button type="button" class="add-sym-btn" data-slug="${escapeHtml(m.slug)}" title="Typical prevalence ~${m.prevalence}%">+ ${escapeHtml(m.label)}</button>`
      )
      .join("");

    const precautionsHtml = (pred.precautions || [])
      .map((p) => `<li>${escapeHtml(p)}</li>`)
      .join("");

    card.innerHTML = `
      <div class="pred-header">
        <div class="pred-title-group">
          <span class="rank-num">${pred.rank}</span>
          <h4 class="pred-name">${escapeHtml(pred.disease)}</h4>
        </div>
        <div class="pred-prob">
          <div class="prob-num">${pred.probability.toFixed(1)}%</div>
          <div class="prob-tier">${escapeHtml(pred.confidence_label)} match</div>
        </div>
      </div>

      <div class="pred-badges">
        <span class="cat-badge ${catStyle.badge}">${escapeHtml(pred.category)}</span>
        ${pred.secondary_tag ? `<span class="cat-badge cat-neuro">${escapeHtml(pred.secondary_tag)}</span>` : ""}
        <span class="urgency-pill urgency-${escapeHtml(pred.urgency_level)}">${escapeHtml(URGENCY_LABELS[pred.urgency_level] || pred.urgency_level)}</span>
        <span class="badge-soft">${escapeHtml(pred.specialist)}</span>
      </div>

      <div class="prob-bar-track">
        <div class="prob-bar-fill" style="width:${Math.min(100, Math.max(2, pred.probability))}%"></div>
      </div>

      <p class="pred-desc">${escapeHtml(pred.description)}</p>

      ${matchedHtml ? `<div class="sub-block"><div class="sub-label">Matched Symptoms</div><div class="tag-row">${matchedHtml}</div></div>` : ""}

      ${missingHtml ? `<div class="sub-block"><div class="sub-label">Refine Differential — Also Check For</div><div class="tag-row">${missingHtml}</div></div>` : ""}

      ${
        precautionsHtml
          ? `<details class="prec-drawer" ${pred.rank === 1 ? "open" : ""}>
               <summary>Recommended Next Steps &amp; Precautions</summary>
               <ul class="precaution-list">${precautionsHtml}</ul>
             </details>`
          : ""
      }
    `;

    card.querySelectorAll(".add-sym-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slug = btn.getAttribute("data-slug");
        if (slug) {
          demoPreset = false;
          state.selectedSlugs.add(slug);
          renderSelectedChips();
          renderSymptomGrid();
          runPrediction();
        }
      });
    });

    listEl.appendChild(card);
  });
}

function renderBenchmarks(info) {
  const ds = info.dataset_summary || {};
  const full = info.full_test_metrics || {};
  const partial = info.partial_test_metrics || {};

  document.getElementById("datasetBadge").textContent =
    `${ds.total_diseases || 66} Diseases • ${ds.total_symptoms || 168} Symptoms`;

  if (info.selected_model) {
    document.getElementById("modelSubtitle").textContent = info.selected_model;
  }

  const kpis = [
    { label: "Held-Out Top-1 Accuracy", value: `${((full.top1_accuracy || 0) * 100).toFixed(1)}%` },
    { label: "Held-Out Top-3 Accuracy", value: `${((full.top3_accuracy || 0) * 100).toFixed(1)}%` },
    { label: "Held-Out Macro F1", value: `${((full.macro_f1 || 0) * 100).toFixed(1)}%` },
    { label: "Partial (2–3 Sym) Top-3", value: `${((partial.top3_accuracy || 0) * 100).toFixed(1)}%` },
    { label: "Training / Test Samples", value: `${(ds.train_samples || 0).toLocaleString()} / ${(ds.test_samples || 0).toLocaleString()}` },
  ];
  document.getElementById("benchmarksGrid").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-box">
        <div class="kpi-value">${escapeHtml(k.value)}</div>
        <div class="kpi-label">${escapeHtml(k.label)}</div>
      </div>`
    )
    .join("");

  const catCounts = ds.category_counts || {};
  document.getElementById("categoryCoverageList").innerHTML = Object.entries(catCounts)
    .map(([cat, cnt]) => {
      const style = CATEGORY_CLASS[cat] || { badge: "cat-chron" };
      return `
        <div class="coverage-row">
          <span class="cat-badge ${style.badge}">${escapeHtml(cat)}</span>
          <strong>${cnt} conditions</strong>
        </div>`;
    })
    .join("");

  const compFull = info.model_comparison_full || {};
  const compPartial = info.model_comparison_partial || {};
  const tbody = document.getElementById("modelComparisonBody");
  tbody.innerHTML = Object.keys(compFull)
    .map((modelName) => {
      const f = compFull[modelName] || {};
      const p = compPartial[modelName] || {};
      const isEns = modelName === "SoftVotingEnsemble";
      return `
        <tr class="${isEns ? "row-highlight" : ""}">
          <td>${escapeHtml(modelName)}</td>
          <td>${((f.top1_accuracy || 0) * 100).toFixed(1)}%</td>
          <td>${((f.top3_accuracy || 0) * 100).toFixed(1)}%</td>
          <td>${((f.macro_f1 || 0) * 100).toFixed(1)}%</td>
          <td>${((p.top3_accuracy || 0) * 100).toFixed(1)}%</td>
        </tr>`;
    })
    .join("");
}

function bindEvents() {
  const textEl = document.getElementById("freeTextInput");
  textEl.addEventListener("input", () => {
    demoPreset = false;
    symptomVersion++;
    window.CaseLab?.clear();
  });
  textEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runPrediction();
    }
  });

  document.getElementById("symptomSearch").addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderSymptomGrid();
  });

  document.getElementById("topKSelect").addEventListener("change", () => {
    if (state.selectedSlugs.size > 0 || textEl.value.trim()) runPrediction();
  });

  document.getElementById("extractBtn").addEventListener("click", extractFromText);
  document.getElementById("analyzeBtn").addEventListener("click", runPrediction);

  document.getElementById("clearAllBtn").addEventListener("click", () => {
    demoPreset = false;
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    state.selectedSlugs.clear();
    textEl.value = "";
    document.getElementById("nlpFeedback").textContent = "";
    document.getElementById("negatedTray").classList.add("hidden");
    document.getElementById("resultsContainer").classList.add("hidden");
    document.getElementById("emptyStateCard").classList.remove("hidden");
    renderSelectedChips();
    renderSymptomGrid();
  });

  const drawer = document.getElementById("benchmarksDrawer");
  document.getElementById("toggleBenchmarksBtn").addEventListener("click", () => {
    drawer.classList.toggle("hidden");
  });
  document.getElementById("closeBenchmarksBtn").addEventListener("click", () => {
    drawer.classList.add("hidden");
  });
}

document.addEventListener("DOMContentLoaded", initApp);
