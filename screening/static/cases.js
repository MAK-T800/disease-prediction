window.CaseLab = (() => {
  const key = "medpredict.workspace.v1";
  const get = (id) => document.getElementById(id);
  const fresh = () => ({
    id: "MP-" + crypto.randomUUID().slice(0, 8).toUpperCase(),
    age: null,
    sex: null,
    pregnant: null,
    diagnosed: null,
    available: [],
    entries: [],
  });

  let db = JSON.parse(sessionStorage.getItem(key) || "null");
  if (!db || !Array.isArray(db.cases) || !db.cases.length) {
    const c = fresh();
    db = { selected: c.id, cases: [c] };
  }
  const current = () => db.cases.find((c) => c.id === db.selected) || db.cases[0];

  function syncBadges() {
    const c = current();
    if (get("caseId")) get("caseId").textContent = c.id;
    if (get("caseReport")) get("caseReport").textContent = "Case report (" + c.entries.length + ")";
    if (get("count")) get("count").textContent = String(c.entries.length);
  }

  function save() {
    sessionStorage.setItem(key, JSON.stringify(db));
    syncBadges();
  }
  save();
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) syncBadges();
  });

  function allAddButtons() {
    return [get("addCase"), get("addCaseInline")].filter(Boolean);
  }

  function allNotes() {
    return [get("caseNote"), get("caseNoteInline")].filter(Boolean);
  }

  function setNotes(txt) {
    allNotes().forEach((el) => {
      el.textContent = txt;
    });
  }

  function clear() {
    allAddButtons().forEach((b) => {
      b.hidden = true;
      b.onclick = null;
    });
    setNotes("");
  }

  const keys = ["age", "sex", "pregnant", "diagnosed"];
  function fill(form) {
    if (!form) return;
    const c = current();
    for (const k of keys) {
      if (form.elements[k] && c[k] !== null) form.elements[k].value = c[k];
    }
    if (form.elements.diabetes && c.diagnosed !== null) {
      form.elements.diabetes.value = c.diagnosed;
    }
  }

  function offer(r, example) {
    clear();
    if (!r) return;
    const buttons = allAddButtons();
    if (!buttons.length) return;
    const c = current();

    if (!example && r.key === "xray" && c.age !== null && c.age >= 18) {
      setNotes("Pediatric images only — check case age.");
      return;
    }
    if (!example && keys.some((k) => r.profile && r.profile[k] != null && c[k] != null && c[k] !== r.profile[k])) {
      setNotes("Differs from active case profile — start a new case on Dashboard to save separately.");
      return;
    }

    const index = c.entries.findIndex((x) => x.key === r.key && x.example === example);
    const label = (index >= 0 ? "Update " : "Save ") + (example ? "demo result" : "to case report");

    buttons.forEach((btn) => {
      btn.hidden = false;
      btn.disabled = false;
      btn.textContent = label;
      btn.onclick = () => {
        const item = { ...r, example };
        const idxNow = c.entries.findIndex((x) => x.key === r.key && x.example === example);
        if (idxNow >= 0) c.entries[idxNow] = item;
        else c.entries.push(item);
        if (!example && r.profile) {
          for (const k of keys) {
            if (c[k] == null && r.profile[k] != null) c[k] = r.profile[k];
          }
        }
        save();
        allAddButtons().forEach((b) => {
          b.hidden = true;
        });
        setNotes("✓ Saved to " + c.id);
      };
    });

    if (example) setNotes("Demo example");
  }

  function create() {
    const c = fresh();
    db.cases.push(c);
    db.selected = c.id;
    save();
    return c;
  }

  function remove() {
    db.cases = db.cases.filter((c) => c.id !== db.selected);
    if (!db.cases.length) create();
    else db.selected = db.cases[0].id;
    save();
  }

  return { db, current, save, create, remove, offer, clear, fill };
})();
