const $ = (id) => document.getElementById(id);
const { db, current, save } = CaseLab;
let filter = "All";
const fields = ["age", "sex", "pregnant", "diagnosed"];
const checks = Array.from(document.querySelectorAll("[name=available]"));

function node(tag, value, cls) {
  const n = document.createElement(tag);
  if (value) n.textContent = value;
  if (cls) n.className = cls;
  return n;
}

function hasActiveProfile(c) {
  return fields.some((f) => c[f] !== null) || (c.available && c.available.length > 0);
}

function evaluateToolFit(k, c) {
  // Returns { state: "neutral" | "matched" | "excluded", label: string }
  const [, , , min, max, tag] = catalogue[k];
  const ageRange = min != null ? `Ages ${min}–${max}` : "All ages";
  const inputLabel = tags[tag] || tag;

  if (!hasActiveProfile(c)) {
    return { state: "neutral", label: `${ageRange} · ${inputLabel}` };
  }

  // Hard exclusions based on explicitly entered demographics
  if (min != null && c.age != null && (c.age < min || c.age > max)) {
    return { state: "excluded", label: `Outside ages ${min}–${max}` };
  }
  if (k === "maternal" && c.pregnant === 0) {
    return { state: "excluded", label: "For pregnancy cases only" };
  }
  if (["anemia", "diabetes"].includes(k) && c.pregnant === 1) {
    return { state: "excluded", label: "Non-pregnant cohort only" };
  }
  if (k === "diabetes" && c.diagnosed === 1) {
    return { state: "excluded", label: "Undiagnosed cohort only" };
  }
  if (k === "xray" && c.age != null && c.age >= 18) {
    return { state: "excluded", label: "Pediatric radiographs (<18) only" };
  }

  // Positive match checks
  const hasTag = c.available.includes(tag) || (tag === "cbc" && c.available.includes("iron"));
  const ageFits = min == null || (c.age != null && c.age >= min && c.age <= max);
  const pregFits = k !== "maternal" || c.pregnant === 1;

  if (k === "symptoms" && (!c.available.length || hasTag)) {
    return { state: "matched", label: "✓ Ready — 66 conditions" };
  }
  if (c.available.length > 0) {
    if (hasTag && ageFits && pregFits) {
      return { state: "matched", label: `✓ Matches (${inputLabel})` };
    }
    return { state: "neutral", label: `${ageRange} · Uses ${inputLabel}` };
  }
  if (c.age != null && ageFits && pregFits) {
    return { state: "matched", label: `✓ Fits age · ${inputLabel}` };
  }

  return { state: "neutral", label: `${ageRange} · ${inputLabel}` };
}

function buildTile(k, fit) {
  const [title, group, desc] = catalogue[k];
  const cls = "tile" + (fit.state === "matched" ? " matched" : fit.state === "excluded" ? " excluded" : "");
  const card = node("a", "", cls);
  card.href = k + ".html";
  card.append(
    node("span", group.toUpperCase(), "label"),
    node("strong", "→", "arrow"),
    node("h3", title),
    node("p", desc, "sub"),
    node("span", fit.label, "why")
  );
  return card;
}

function renderTools() {
  const c = current();
  const search = $("search").value.trim().toLowerCase();
  const suggestions = $("suggestions");
  const list = $("cards");
  suggestions.replaceChildren();
  list.replaceChildren();

  const urgent = c.entries.some((r) => !r.example && r.status === "emergency");
  $("emergency").hidden = !urgent;
  $("emergency").textContent =
    "An emergency warning was recorded for this case. In India call 112 immediately — do not wait for research scores.";

  const profileActive = hasActiveProfile(c);

  for (const [k, data] of Object.entries(catalogue)) {
    const fit = evaluateToolFit(k, c);
    if (!urgent && profileActive && fit.state === "matched") {
      suggestions.append(buildTile(k, fit));
    }
    const inGroup = filter === "All" || data[1] === filter;
    const inSearch = !search || [k, ...data, tags[data[5]]].join(" ").toLowerCase().includes(search);
    if (inGroup && inSearch) {
      list.append(buildTile(k, fit));
    }
  }

  const n = suggestions.childElementCount;
  $("suggestedWrap").hidden = !profileActive || urgent || n === 0;
  $("nSuggested").textContent = `${n} matched`;

  if (!list.childElementCount) {
    list.append(node("p", "No tools match your search or category filter.", "empty"));
  }

  for (const btn of $("filters").children) {
    const active = btn.textContent === filter;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active);
  }
}

function renderReports() {
  const c = current();
  const box = $("entries");
  box.replaceChildren();
  $("count").textContent = String(c.entries.length);
  $("pdf").disabled = !c.entries.length;
  $("pdfStatus").textContent = "";

  if (!c.entries.length) {
    box.append(
      node(
        "p",
        "No results saved yet. Run any screening tool and click 'Save to case report' inside the result card.",
        "empty"
      )
    );
    return;
  }

  for (const item of [...c.entries].sort((a, b) => Number(a.example) - Number(b.example))) {
    const [title, , , , , , note] = catalogue[item.key];
    const card = node("section", "", "entry" + (item.example ? " example" : ""));
    const line = node("div", "", "heading");
    line.append(
      node(
        "span",
        (item.example ? "DEMO EXAMPLE" : "CASE RESULT") + " · " + item.status.replaceAll("_", " ").toUpperCase(),
        "label"
      ),
      node("time", new Date(item.when).toLocaleString())
    );
    card.append(line, node("h3", title), node("b", item.headline));
    for (const txt of item.details) card.append(node("p", txt));
    card.append(node("small", note));
    const remove = node("button", "Remove from report", "link");
    remove.type = "button";
    remove.onclick = () => {
      c.entries = c.entries.filter((r) => r !== item);
      save();
      renderReports();
      renderTools();
    };
    card.append(remove);
    box.append(card);
  }
}

function syncView() {
  const report = location.hash === "#report";
  $("dashboard").hidden = report;
  $("report").hidden = !report;
  if ($("heroBanner")) $("heroBanner").hidden = report;
  document.querySelectorAll(".top-nav a").forEach((a) => {
    if (a.getAttribute("href")?.startsWith("#")) {
      a.classList.toggle("active", a.hash === (report ? "#report" : "#dashboard"));
    }
  });
}

function autoSaveProfile() {
  const c = current();
  for (const key of fields) {
    const raw = $(key).value;
    c[key] = raw === "" ? null : Number(raw);
  }
  c.available = checks.filter((e) => e.checked).map((e) => e.value);
  save();
  $("feedback").textContent = hasActiveProfile(c) ? "✓ Filter active (auto-saved)" : "";
  renderTools();
}

function renderAll() {
  const c = current();
  $("switch").replaceChildren(...db.cases.map((x) => new Option(x.id, x.id)));
  $("switch").value = c.id;
  for (const key of fields) $(key).value = c[key] ?? "";
  checks.forEach((el) => {
    el.checked = c.available.includes(el.value);
  });
  $("feedback").textContent = hasActiveProfile(c) ? "✓ Filter active" : "";
  renderTools();
  renderReports();
  syncView();
}

$("profile").addEventListener("input", autoSaveProfile);
$("profile").addEventListener("change", autoSaveProfile);
$("profile").addEventListener("submit", (e) => {
  e.preventDefault();
  autoSaveProfile();
});

if ($("clearProfile")) {
  $("clearProfile").onclick = () => {
    const c = current();
    for (const key of fields) c[key] = null;
    c.available = [];
    save();
    renderAll();
  };
}

$("newCase").onclick = () => {
  CaseLab.create();
  location.hash = "dashboard";
  renderAll();
};

$("switch").onchange = () => {
  db.selected = $("switch").value;
  save();
  renderAll();
};

$("delete").onclick = () => {
  if (confirm("Delete case " + current().id + " and its saved report items?")) {
    CaseLab.remove();
    renderAll();
  }
};

$("search").oninput = renderTools;
for (const btn of $("filters").children) {
  btn.onclick = () => {
    filter = btn.textContent;
    renderTools();
  };
}

$("pdf").onclick = async () => {
  const c = current();
  const id = c.id;
  if (window.STATIC_PRINT_PDF) {
    if ($("printProfile") && typeof describeCase === "function") {
      $("printProfile").textContent = describeCase(c);
    }
    window.print();
    return;
  }
  $("pdf").disabled = true;
  try {
    const res = await fetch("/api/report.pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...c,
        entries: [...c.entries].sort((a, b) => Number(a.example) - Number(b.example)),
      }),
    });
    if (!res.ok) throw Error();
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement("a");
    a.href = url;
    a.download = id + ".pdf";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  } catch {
    $("pdfStatus").textContent = "PDF export unavailable — check server or saved results.";
  } finally {
    $("pdf").disabled = !current().entries.length;
  }
};

window.addEventListener("hashchange", syncView);
renderAll();
