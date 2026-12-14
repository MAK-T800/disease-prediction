/* Browser-side clinical NLP symptom extractor + 66-disease ensemble & red-flag triage engine */
window.SymptomBrowserEngine = (() => {
  const SYMPTOM_SYNONYMS = {
    "coughing up blood": "coughing_up_blood",
    "coughing blood": "coughing_up_blood",
    "blood in sputum": "coughing_up_blood",
    "blood in phlegm": "coughing_up_blood",
    "bloody phlegm": "coughing_up_blood",
    "spitting up blood": "coughing_up_blood",
    "hemoptysis": "coughing_up_blood",
    "blood in stool": "blood_in_stool",
    "bloody stool": "blood_in_stool",
    "blood in poop": "blood_in_stool",
    "rectal bleeding": "blood_in_stool",
    "black tarry stool": "blood_in_stool",
    "black stools": "blood_in_stool",
    "melena": "blood_in_stool",
    "blood in urine": "blood_in_urine",
    "blood in pee": "blood_in_urine",
    "bloody urine": "blood_in_urine",
    "pink urine": "blood_in_urine",
    "hematuria": "blood_in_urine",
    "breast lump": "breast_lump",
    "lump in breast": "breast_lump",
    "lump in my breast": "breast_lump",
    "breast mass": "breast_lump",
    "nipple discharge": "nipple_discharge",
    "bloody nipple": "nipple_discharge",
    "inverted nipple": "nipple_discharge",
    "painless swollen lymph nodes": "painless_lymph_node_swelling",
    "painless lump in neck": "painless_lymph_node_swelling",
    "painless lymph node": "painless_lymph_node_swelling",
    "swollen glands": "swelled_lymph_nodes",
    "swollen lymph nodes": "swelled_lymph_nodes",
    "enlarged lymph nodes": "swelled_lymph_nodes",
    "lump in neck": "painless_lymph_node_swelling",
    "lump in armpit": "painless_lymph_node_swelling",
    "night sweats": "night_sweats",
    "drenched in sweat": "night_sweats",
    "drenching sweats": "night_sweats",
    "sweating at night": "night_sweats",
    "easy bruising": "easy_bruising",
    "bruising easily": "easy_bruising",
    "unexplained bruises": "easy_bruising",
    "bleeding gums": "frequent_bleeding_gums_nose",
    "frequent nosebleeds": "frequent_bleeding_gums_nose",
    "nosebleeds": "frequent_bleeding_gums_nose",
    "difficulty swallowing": "difficulty_swallowing",
    "trouble swallowing": "difficulty_swallowing",
    "hard to swallow": "difficulty_swallowing",
    "food getting stuck": "difficulty_swallowing",
    "dysphagia": "difficulty_swallowing",
    "feeling full quickly": "early_satiety",
    "full after a few bites": "early_satiety",
    "early satiety": "early_satiety",
    "changing mole": "changing_skin_mole",
    "weird mole": "changing_skin_mole",
    "growing mole": "changing_skin_mole",
    "dark irregular mole": "changing_skin_mole",
    "asymmetric mole": "changing_skin_mole",
    "hoarse voice": "hoarseness",
    "hoarseness": "hoarseness",
    "raspy voice": "hoarseness",
    "lost my voice": "hoarseness",
    "change in bowel habits": "persistent_change_in_bowel_habits",
    "narrow stools": "persistent_change_in_bowel_habits",
    "alternating constipation and diarrhea": "persistent_change_in_bowel_habits",
    "bone pain": "bone_pain",
    "aching bones": "bone_pain",
    "unexplained lump": "unexplained_lump",
    "skin lump": "unexplained_lump",
    "losing weight": "weight_loss",
    "unexplained weight loss": "weight_loss",
    "lost weight": "weight_loss",
    "weight loss": "weight_loss",
    "dropping weight": "weight_loss",
    "pelvic pain": "pelvic_pain",
    "morning headache": "morning_headache",
    "morning headaches": "morning_headache",
    "headache in the morning": "morning_headache",
    "headaches in the morning": "morning_headache",
    "waking up with headache": "morning_headache",
    "waking up with headaches": "morning_headache",
    "waking up with a headache": "morning_headache",
    "headache worse in the morning": "morning_headache",
    "seizure": "seizures",
    "seizures": "seizures",
    "convulsions": "seizures",
    "convulsion": "seizures",
    "epileptic fit": "seizures",
    "had a fit": "seizures",
    "weakness on one side": "unilateral_weakness",
    "one sided weakness": "unilateral_weakness",
    "one-sided weakness": "unilateral_weakness",
    "left arm weak": "unilateral_weakness",
    "right arm weak": "unilateral_weakness",
    "cannot move my arm": "unilateral_weakness",
    "cant move one side": "unilateral_weakness",
    "paralysis on one side": "unilateral_weakness",
    "facial droop": "facial_droop",
    "drooping face": "facial_droop",
    "face drooping": "facial_droop",
    "crooked smile": "facial_droop",
    "cant smile evenly": "facial_droop",
    "half my face is drooping": "facial_droop",
    "slurred speech": "slurred_speech",
    "slurring words": "slurred_speech",
    "speech is slurred": "slurred_speech",
    "trouble speaking": "difficulty_speaking_aphasia",
    "difficulty speaking": "difficulty_speaking_aphasia",
    "cant find words": "difficulty_speaking_aphasia",
    "word finding difficulty": "difficulty_speaking_aphasia",
    "aphasia": "difficulty_speaking_aphasia",
    "stiff neck": "stiff_neck",
    "neck stiffness": "stiff_neck",
    "cant bend neck": "stiff_neck",
    "sensitive to light": "photophobia",
    "sensitivity to light": "photophobia",
    "bright light hurts": "photophobia",
    "photophobia": "photophobia",
    "sensitive to noise": "noise_sensitivity",
    "sensitivity to noise": "noise_sensitivity",
    "loud sounds hurt": "noise_sensitivity",
    "memory loss": "memory_loss",
    "forgetting things": "memory_loss",
    "memory problems": "memory_loss",
    "forgetfulness": "memory_loss",
    "resting tremor": "resting_tremor",
    "hand tremor": "resting_tremor",
    "shaking hands": "resting_tremor",
    "hands shaking at rest": "resting_tremor",
    "trembling hands": "resting_tremor",
    "muscle rigidity": "muscle_rigidity",
    "rigid muscles": "muscle_rigidity",
    "stiff muscles": "muscle_rigidity",
    "slowness of movement": "slowness_of_movement",
    "moving slowly": "slowness_of_movement",
    "slow movement": "slowness_of_movement",
    "bradykinesia": "slowness_of_movement",
    "shuffling walk": "gait_imbalance",
    "shuffling gait": "gait_imbalance",
    "trouble walking straight": "gait_imbalance",
    "loss of balance": "gait_imbalance",
    "losing my balance": "gait_imbalance",
    "unsteady walking": "gait_imbalance",
    "gait imbalance": "gait_imbalance",
    "numbness": "numbness_or_tingling",
    "tingling": "numbness_or_tingling",
    "pins and needles": "numbness_or_tingling",
    "numb hands": "numbness_or_tingling",
    "numb legs": "numbness_or_tingling",
    "double vision": "double_vision",
    "seeing double": "double_vision",
    "blurry vision": "blurred_and_distorted_vision",
    "blurred vision": "blurred_and_distorted_vision",
    "fuzzy vision": "blurred_and_distorted_vision",
    "ringing in ears": "ear_ringing_tinnitus",
    "ringing in my ears": "ear_ringing_tinnitus",
    "tinnitus": "ear_ringing_tinnitus",
    "fainting": "fainting_syncope",
    "passed out": "fainting_syncope",
    "blacked out": "fainting_syncope",
    "lost consciousness": "fainting_syncope",
    "confusion": "confusion_disorientation",
    "confused": "confusion_disorientation",
    "disoriented": "confusion_disorientation",
    "brain fog": "confusion_disorientation",
    "tearing in one eye": "eye_tearing_unilateral",
    "one eye watering": "eye_tearing_unilateral",
    "pain behind eye": "pain_behind_the_eyes",
    "pain behind my eye": "pain_behind_the_eyes",
    "pain behind the eyes": "pain_behind_the_eyes",
    "headache": "headache",
    "headaches": "headache",
    "pounding head": "headache",
    "high fever": "high_fever",
    "fever": "high_fever",
    "running a temperature": "high_fever",
    "mild fever": "mild_fever",
    "low grade fever": "mild_fever",
    "slight fever": "mild_fever",
    "vomiting": "vomiting",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "nausea": "nausea",
    "nauseous": "nausea",
    "cough": "cough",
    "coughing": "cough",
    "dry cough": "dry_cough",
    "shortness of breath": "breathlessness",
    "short of breath": "breathlessness",
    "out of breath": "breathlessness",
    "hard to breathe": "breathlessness",
    "difficulty breathing": "breathlessness",
    "breathless": "breathlessness",
    "chest pain": "chest_pain",
    "chest tightness": "chest_tightness",
    "tight chest": "chest_tightness",
    "racing heart": "heart_palpitations",
    "heart pounding": "heart_palpitations",
    "palpitations": "heart_palpitations",
    "sore throat": "sore_throat",
    "scratchy throat": "throat_irritation",
    "throat hurts": "sore_throat",
    "runny nose": "runny_nose",
    "stuffy nose": "nasal_congestion",
    "blocked nose": "nasal_congestion",
    "nasal congestion": "nasal_congestion",
    "sinus pressure": "facial_sinus_pressure",
    "sinus pain": "facial_sinus_pressure",
    "sneezing": "continuous_sneezing",
    "body aches": "body_aches",
    "aching all over": "body_aches",
    "muscle aches": "muscle_pain",
    "joint pain": "joint_pain",
    "back pain": "back_pain",
    "stomach pain": "stomach_pain",
    "abdominal pain": "abdominal_pain",
    "belly pain": "abdominal_pain",
    "heartburn": "acidity",
    "acid reflux": "acidity",
    "indigestion": "indigestion",
    "diarrhea": "diarrhoea",
    "loose stools": "diarrhoea",
    "constipation": "constipation",
    "tired": "fatigue",
    "exhausted": "fatigue",
    "fatigue": "fatigue",
    "extreme tiredness": "fatigue",
    "chills": "chills",
    "shivering": "shivering",
    "sweating": "sweating",
    "dizzy": "dizziness",
    "dizziness": "dizziness",
    "lightheaded": "dizziness",
    "room spinning": "spinning_movements",
    "vertigo": "spinning_movements",
    "yellow skin": "yellowish_skin",
    "jaundice": "yellowish_skin",
    "yellow eyes": "yellowing_of_eyes",
    "dark urine": "dark_urine",
    "burning urination": "burning_micturition",
    "burns when i pee": "burning_micturition",
    "painful urination": "burning_micturition",
    "itchy skin": "itching",
    "itching": "itching",
    "skin rash": "skin_rash",
    "rash": "skin_rash",
    "pale skin": "pale_skin",
    "loss of appetite": "loss_of_appetite",
    "not hungry": "loss_of_appetite",
    "no appetite": "loss_of_appetite",
    "loss of smell": "loss_of_smell",
    "cant smell": "loss_of_smell",
    "loss of taste": "altered_taste",
    "cant taste": "altered_taste",
    "anxious": "anxiety",
    "panic attack": "anxiety",
    "insomnia": "sleep_disturbance",
    "cant sleep": "sleep_disturbance",
    "trouble sleeping": "sleep_disturbance",
    "phlegm": "phlegm",
    "mucus": "phlegm",
  };

  const NEGATION_EXPANSIONS = {
    high_fever: ["high_fever", "mild_fever"],
    cough: ["cough", "dry_cough"],
  };

  const NEG_CUE = /\b(?:no|not|without|denies|deny|never|neither|nor|none|dont|don't|doesnt|doesn't|didnt|didn't|havent|haven't|aint)\b/gi;
  const CLAUSE_SPLIT = /[.,;!?]+|\b(?:but|however|although|except|yet|though)\b/i;

  const URGENCY_RANK = { routine_self_care: 0, schedule_doctor: 1, urgent_specialist: 2, emergency: 3 };
  const TRIAGE_COPY = {
    emergency: {
      title: "Immediate Emergency Evaluation Recommended",
      message: "Your symptom pattern includes high-risk emergency warning signs (such as possible stroke, meningitis/encephalitis, or acute cardiac event). In India call 112 or go to the nearest emergency department immediately.",
    },
    urgent_specialist: {
      title: "Prompt Specialist / Diagnostic Workup Advised",
      message: "Some reported symptoms or top differential possibilities (including potential oncology, neurological, or serious infectious conditions) warrant prompt evaluation by a physician or specialist within days.",
    },
    schedule_doctor: {
      title: "Schedule a Physician Appointment",
      message: "These symptoms warrant a standard clinical evaluation with a primary care doctor or specialist to confirm the cause.",
    },
    routine_self_care: {
      title: "Routine Monitoring & Primary Care Follow-Up",
      message: "Leading possibilities are commonly manageable day-to-day conditions. Rest, stay hydrated, and consult a doctor if symptoms worsen or persist.",
    },
  };

  let catalogPromise = null;
  let weightsPromise = null;

  async function loadMeta() {
    if (!catalogPromise) {
      catalogPromise = Promise.all([
        fetch("symptoms.json").then((r) => r.json()),
        fetch("symptoms-meta.json").then((r) => r.json()),
      ]).then(([symptoms, meta]) => {
        const slugMap = new Map(symptoms.map((s) => [s.slug, s]));
        const phraseMap = new Map();
        for (const s of symptoms) {
          phraseMap.set(s.slug.replace(/_/g, " ").toLowerCase(), s.slug);
          const clean = s.label.replace(/\([^)]*\)/g, "").replace(/[^a-zA-Z0-9\s]+/g, " ").replace(/\s+/g, " ").trim().toLowerCase();
          if (clean.length >= 4) phraseMap.set(clean, s.slug);
        }
        for (const [p, slug] of Object.entries(SYMPTOM_SYNONYMS)) {
          if (slugMap.has(slug)) phraseMap.set(p, slug);
        }
        const sortedPhrases = [...phraseMap.entries()]
          .sort((a, b) => b[0].length - a[0].length)
          .map(([p, slug]) => ({
            phrase: p,
            slug,
            regex: new RegExp("\\b" + p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\b", "gi"),
          }));
        return { symptoms, meta, slugMap, sortedPhrases };
      });
    }
    return catalogPromise;
  }

  function isNegatedAt(clause, matchIndex) {
    const prefix = clause.slice(0, matchIndex);
    const matches = [...prefix.matchAll(NEG_CUE)];
    if (!matches.length) return false;
    const last = matches[matches.length - 1];
    const between = prefix.slice(last.index + last[0].length).trim();
    const words = between.match(/[a-zA-Z']+/g) || [];
    return words.length <= 5;
  }

  function extractSlugs(text, ctx) {
    if (!text || !text.trim()) return { matched: [], negated: [] };
    const matchedSet = new Set();
    const negatedSet = new Set();
    const clauses = text.split(CLAUSE_SPLIT).map((c) => c.trim()).filter(Boolean);

    for (const rawClause of clauses) {
      const clause = rawClause.replace(/\bno\s+appetite\b/gi, "loss of appetite");
      const spans = [];
      for (const { slug, regex } of ctx.sortedPhrases) {
        regex.lastIndex = 0;
        let m;
        while ((m = regex.exec(clause)) !== null) {
          const start = m.index, end = start + m[0].length;
          if (spans.some(([s, e]) => !(end <= s || start >= e))) continue;
          spans.push([start, end]);
          if (isNegatedAt(clause, start)) {
            for (const exp of NEGATION_EXPANSIONS[slug] || [slug]) {
              if (ctx.slugMap.has(exp)) negatedSet.add(exp);
            }
          } else {
            matchedSet.add(slug);
          }
        }
      }
    }
    const matched = [...matchedSet].filter((s) => !negatedSet.has(s));
    return { matched, negated: [...negatedSet] };
  }

  function evaluateEnsemble(model, activeSet) {
    const x = model.features.map((s) => (activeSet.has(s) ? 1 : 0));
    function leaf(t) {
      while (Array.isArray(t)) t = t[1 + x[t[0]]];
      return t;
    }
    function softmax(v) {
      const max = Math.max(...v),
        exp = v.map((n) => Math.exp(n - max)),
        sum = exp.reduce((u, n) => u + n, 0);
      return exp.map((n) => n / sum);
    }
    const lrProbs = softmax(
      model.coefficients.map((row, i) => row.reduce((n, c, j) => n + c * x[j], model.bias[i]))
    );
    const rfProbs = model.labels.map(() => 0);
    const gbRaw = model.labels.map(() => 0);
    for (const tree of model.trees) {
      for (const [j, p] of Object.entries(leaf(tree))) rfProbs[j] += p / model.trees.length;
    }
    model.boosting.forEach((tree, i) => {
      gbRaw[i % gbRaw.length] += leaf(tree);
    });
    const gbProbs = softmax(gbRaw);
    const [wl, wf, wg] = model.weights;
    return model.labels.map((name, i) => ({
      idx: i,
      name,
      prob: (lrProbs[i] * wl + rfProbs[i] * wf + gbProbs[i] * wg) / (wl + wf + wg),
    }));
  }

  function buildTriage(activeSet, topPredictions, slugMap) {
    const alerts = [];
    let level = "routine_self_care";
    const bump = (next) => {
      if (URGENCY_RANK[next] > URGENCY_RANK[level]) level = next;
    };

    const strokeSigns = ["unilateral_weakness", "facial_droop", "slurred_speech", "difficulty_speaking_aphasia"];
    if (strokeSigns.filter((s) => activeSet.has(s)).length >= 2) {
      bump("emergency");
      alerts.push({
        title: "Acute Stroke Warning Signs (FAST)",
        detail: "Combination of facial droop, one-sided weakness, or speech impairment requires immediate emergency care (Call 112).",
      });
    }
    if (activeSet.has("high_fever") && ["stiff_neck", "seizures", "confusion_disorientation", "altered_sensorium"].some((s) => activeSet.has(s))) {
      bump("emergency");
      alerts.push({
        title: "Acute Brain / Meningeal Inflammation Warning",
        detail: "High fever paired with stiff neck, seizures, or confusion requires immediate emergency hospital evaluation.",
      });
    }
    if (activeSet.has("chest_pain") && ["breathlessness", "sweating", "heart_palpitations"].some((s) => activeSet.has(s))) {
      bump("emergency");
      alerts.push({
        title: "Acute Chest Pain Warning",
        detail: "Chest pain accompanied by shortness of breath or sweating requires immediate emergency cardiac evaluation.",
      });
    }

    const urgentFlags = {
      seizures: "New or recurrent seizures require urgent neurological assessment.",
      coughing_up_blood: "Coughing up blood warrants prompt pulmonary/oncology evaluation and chest imaging.",
      blood_in_stool: "Rectal bleeding or blood in stool warrants prompt gastroenterological evaluation.",
      blood_in_urine: "Visible blood in urine warrants prompt urological workup.",
      breast_lump: "A new breast lump should be promptly evaluated with clinical imaging.",
      changing_skin_mole: "An evolving or asymmetric skin mole should be promptly examined by a dermatologist.",
      painless_lymph_node_swelling: "Persistent painless swollen lymph nodes merit prompt hematology/physician review.",
    };
    for (const [slug, detail] of Object.entries(urgentFlags)) {
      if (activeSet.has(slug)) {
        bump("urgent_specialist");
        alerts.push({ title: "Red-Flag Symptom: " + (slugMap.get(slug)?.label || slug), detail });
      }
    }

    if (topPredictions.length) {
      const lead = topPredictions[0];
      if (lead.probability >= 25.0) bump(lead.urgency_level);
      if (topPredictions[1] && topPredictions[1].urgency_level === "emergency" && topPredictions[1].probability >= 20.0) {
        bump("emergency");
      }
    }

    return {
      level,
      title: TRIAGE_COPY[level].title,
      message: TRIAGE_COPY[level].message,
      recommended_specialist:
        level === "emergency"
          ? "Emergency Medicine (Call 112 Immediately)"
          : (topPredictions[0]?.specialist || "General Physician"),
      red_flag_alerts: alerts,
    };
  }

  return {
    async getSymptomsPayload() {
      const { symptoms, meta } = await loadMeta();
      return { systems: meta.systems, categories: meta.categories, symptoms, presets: meta.presets };
    },

    async getModelInfo() {
      const { meta } = await loadMeta();
      return meta.metrics;
    },

    async extractFromText(text) {
      const ctx = await loadMeta();
      const { matched, negated } = extractSlugs(text, ctx);
      return {
        matched_symptoms: matched.map((s) => ({
          slug: s,
          label: ctx.slugMap.get(s)?.label || s,
          system: ctx.slugMap.get(s)?.system || "Systemic & General",
        })),
        negated_symptoms: negated.map((s) => ({
          slug: s,
          label: ctx.slugMap.get(s)?.label || s,
        })),
      };
    },

    async predict(payload) {
      const ctx = await loadMeta();
      weightsPromise ??= readWeights("ranking");
      const model = await weightsPromise;

      const picker = (payload.symptoms || []).filter((s) => ctx.slugMap.has(s));
      const pickerSet = new Set(picker);
      const { matched, negated } = extractSlugs(payload.text || "", ctx);
      const negatedSet = new Set(negated);
      const activeSet = new Set([...pickerSet, ...matched.filter((s) => !negatedSet.has(s))]);
      const activeSlugs = [...activeSet].sort();

      if (!activeSlugs.length) {
        return {
          ok: false,
          error: "Please select at least one symptom or describe your symptoms in text.",
          active_symptoms: [],
          extracted_from_text: [],
          negated_from_text: negated.map((s) => ({ slug: s, label: ctx.slugMap.get(s)?.label || s })),
        };
      }

      const rawScores = evaluateEnsemble(model, activeSet);
      const catTotals = Object.fromEntries(ctx.meta.categories.map((c) => [c, 0]));
      for (const r of rawScores) {
        const cat = ctx.meta.disease_metadata[r.name]?.category || "Day-to-Day & Common";
        catTotals[cat] = (catTotals[cat] || 0) + r.prob;
      }
      const category_distribution = Object.entries(catTotals)
        .map(([category, p]) => ({ category, probability: Math.round(p * 1000) / 10 }))
        .sort((a, b) => b.probability - a.probability);

      const sorted = [...rawScores].sort((a, b) => b.prob - a.prob);
      const topK = Math.max(1, Math.min(Number(payload.top_k || 5), sorted.length));

      const predictions = sorted.slice(0, topK).map((r, idx) => {
        const probPct = Math.round(r.prob * 1000) / 10;
        const dMeta = ctx.meta.disease_metadata[r.name] || {};
        const profileList = ctx.meta.profiles[r.name] || [];

        const matched_symptoms = [];
        const missing_key_symptoms = [];
        for (const [fIdx, prevPct, wScore] of profileList) {
          const slug = model.features[fIdx];
          if (activeSet.has(slug)) {
            matched_symptoms.push({
              slug,
              label: ctx.slugMap.get(slug)?.label || slug,
              weight_score: wScore,
              prevalence: prevPct,
            });
          } else if (!negatedSet.has(slug) && prevPct >= 45 && missing_key_symptoms.length < 3) {
            missing_key_symptoms.push({
              slug,
              label: ctx.slugMap.get(slug)?.label || slug,
              prevalence: prevPct,
            });
          }
        }

        return {
          rank: idx + 1,
          disease: r.name,
          probability: probPct,
          confidence_label: probPct >= 45 ? "High" : probPct >= 18 ? "Moderate" : "Possible / Low",
          category: dMeta.category || "Day-to-Day & Common",
          secondary_tag: dMeta.secondary_tag || null,
          urgency_level: dMeta.urgency_level || "schedule_doctor",
          specialist: dMeta.specialist || "General Physician",
          description: dMeta.description || "",
          precautions: dMeta.precautions || [],
          matched_symptoms,
          missing_key_symptoms,
        };
      });

      const specialist_watch = [];
      for (const r of sorted.slice(0, 10)) {
        const probPct = Math.round(r.prob * 1000) / 10;
        if (probPct < 5.0) break;
        const dMeta = ctx.meta.disease_metadata[r.name] || {};
        if (
          dMeta.category === "Oncology (Cancer)" ||
          dMeta.category === "Brain & Neurological" ||
          dMeta.secondary_tag === "Brain & Neurological"
        ) {
          specialist_watch.push({
            disease: r.name,
            category: dMeta.category,
            probability: probPct,
            urgency_level: dMeta.urgency_level || "urgent_specialist",
            specialist: dMeta.specialist || "Specialist",
          });
        }
      }

      const triage = buildTriage(activeSet, predictions, ctx.slugMap);
      const lead = predictions[0];
      const summary = {
        key: "symptoms",
        status: triage.level === "emergency" ? "emergency" : "research",
        profile: {},
        when: new Date().toISOString(),
        headline: lead ? `Top match: ${lead.disease} (${lead.probability.toFixed(1)}%)` : "Symptom ranking",
        details: [
          "Selected symptoms: " + activeSlugs.map((s) => ctx.slugMap.get(s)?.label || s).join(", "),
          ...predictions.slice(0, 3).map((p) => `#${p.rank} ${p.disease} · ${p.probability.toFixed(1)}% (${p.category})`),
        ],
      };

      return {
        ok: true,
        active_symptoms: activeSlugs.map((s) => ({
          slug: s,
          label: ctx.slugMap.get(s)?.label || s,
          system: ctx.slugMap.get(s)?.system || "Systemic & General",
        })),
        extracted_from_text: matched.map((s) => ({ slug: s, label: ctx.slugMap.get(s)?.label || s })),
        negated_from_text: negated.map((s) => ({ slug: s, label: ctx.slugMap.get(s)?.label || s })),
        triage,
        category_distribution,
        predictions,
        specialist_watch: specialist_watch.slice(0, 5),
        summary,
      };
    },
  };
})();
