"""Hybrid clinical NLP symptom extractor: synonym lexicon + clause-aware negation + TF-IDF fuzzy matching."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated natural-language clinical phrases -> canonical symptom slugs.
SYMPTOM_SYNONYMS: dict[str, str] = {
    # Oncology & Red Flags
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
    # Brain & Neurological
    "morning headache": "morning_headache",
    "headache in the morning": "morning_headache",
    "headaches in the morning": "morning_headache",
    "waking up with headache": "morning_headache",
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
    # Day-to-Day, Respiratory, GI, General
    "headache": "headache",
    "headaches": "headache",
    "migraine": "headache",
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
    "feeling sick to my stomach": "nausea",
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
}

# Negation of generic terms can suppress closely linked fever/cough variants cleanly.
NEGATION_EXPANSIONS: dict[str, list[str]] = {
    "high_fever": ["high_fever", "mild_fever"],
    "cough": ["cough", "dry_cough"],
}

NEGATION_REGEX = re.compile(
    r"\b(?:no|not|without|denies|deny|never|neither|nor|none|dont|don't|doesnt|doesn't|didnt|didn't|havent|haven't|haven t|aint)\b",
    re.IGNORECASE,
)

CLAUSE_SPLIT_REGEX = re.compile(r"[.,;!?]+|\b(?:but|however|although|except|yet|though)\b", re.IGNORECASE)

STOPWORDS = {
    "i", "me", "my", "we", "have", "has", "had", "been", "am", "is", "are", "was", "were",
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "at", "with", "from",
    "very", "really", "some", "also", "feel", "feeling", "felt", "getting", "since",
    "days", "day", "weeks", "week", "months", "month", "today", "yesterday", "lately",
    "trying", "without", "much", "more", "less", "like", "just", "that", "this", "it",
}


class SymptomNLPExtractor:
    """Extracts canonical symptom slugs from free-text descriptions with negation awareness."""

    def __init__(self, symptom_catalog: list[dict[str, Any]]) -> None:
        self.valid_slugs = {item["slug"] for item in symptom_catalog}
        self.slug_to_label = {item["slug"]: item["label"] for item in symptom_catalog}

        # Build phrase -> slug lookup (canonical labels + curated synonyms), longest phrases first.
        phrase_map: dict[str, str] = {}
        for item in symptom_catalog:
            slug = item["slug"]
            clean_slug_phrase = slug.replace("_", " ").lower()
            clean_label = re.sub(r"\([^)]*\)", "", item["label"]).lower()
            clean_label = re.sub(r"[^a-z0-9\s]+", " ", clean_label)
            clean_label = re.sub(r"\s+", " ", clean_label).strip()
            phrase_map[clean_slug_phrase] = slug
            if clean_label and len(clean_label) >= 4:
                phrase_map[clean_label] = slug

        for phrase, slug in SYMPTOM_SYNONYMS.items():
            if slug in self.valid_slugs:
                phrase_map[phrase.lower().strip()] = slug

        self.phrase_map = phrase_map
        self._sorted_phrases = sorted(phrase_map.keys(), key=len, reverse=True)
        self._phrase_patterns: list[tuple[re.Pattern[str], str, str]] = [
            (re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE), p, slug)
            for p, slug in ((p, phrase_map[p]) for p in self._sorted_phrases)
        ]

        # Build TF-IDF char n-gram index for typo-tolerant fallback matching.
        self._index_phrases = list(phrase_map.keys())
        self._index_slugs = [phrase_map[p] for p in self._index_phrases]
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._index_matrix = self._vectorizer.fit_transform(self._index_phrases)

    @staticmethod
    def _is_negated_at(clause_text: str, match_start: int) -> bool:
        """Check whether a negation cue precedes match_start within a 5-word local window."""
        prefix = clause_text[:match_start]
        neg_matches = list(NEGATION_REGEX.finditer(prefix))
        if not neg_matches:
            return False
        last_neg = neg_matches[-1]
        between = prefix[last_neg.end():].strip()
        # Special guard: "losing weight without trying" — 'without' came AFTER 'losing weight', so prefix won't see it.
        # Within prefix, count words between negation cue and the symptom phrase.
        words_between = [w for w in re.findall(r"[a-zA-Z']+", between) if w]
        return len(words_between) <= 5

    def _fuzzy_match_clause(self, clause_text: str, already_spans: list[tuple[int, int]]) -> list[tuple[str, bool]]:
        """Run typo-tolerant TF-IDF matching on uncovered word windows in a clause."""
        results: list[tuple[str, bool]] = []
        tokens = list(re.finditer(r"[a-zA-Z]+", clause_text.lower()))
        if not tokens:
            return results

        def overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in already_spans)

        # Check 1-to-3 word candidate n-grams that are not stopwords and not already matched.
        candidates: list[tuple[str, int, int]] = []
        for n in (3, 2, 1):
            for i in range(len(tokens) - n + 1):
                span_tokens = tokens[i : i + n]
                start = span_tokens[0].start()
                end = span_tokens[-1].end()
                if overlaps(start, end):
                    continue
                words = [t.group(0) for t in span_tokens]
                if all(w in STOPWORDS for w in words):
                    continue
                if n == 1 and (len(words[0]) < 5 or words[0] in STOPWORDS):
                    continue
                # Skip windows starting with negation words so they don't distort cosine score
                if words[0] in {"no", "not", "without", "never", "neither", "nor", "denies"}:
                    continue
                cand = " ".join(words)
                if len(cand) >= 5:
                    candidates.append((cand, start, end))

        if not candidates:
            return results

        cand_texts = [c[0] for c in candidates]
        cand_mat = self._vectorizer.transform(cand_texts)
        sims = cosine_similarity(cand_mat, self._index_matrix)

        for idx, (cand_text, start, end) in enumerate(candidates):
            best_col = int(np.argmax(sims[idx]))
            best_score = float(sims[idx, best_col])
            # Slightly higher bar for single words to prevent spurious matches
            threshold = 0.78 if " " not in cand_text else 0.72
            if best_score >= threshold and not overlaps(start, end):
                slug = self._index_slugs[best_col]
                is_neg = self._is_negated_at(clause_text, start)
                results.append((slug, is_neg))
                already_spans.append((start, end))

        return results

    def extract(self, text: str) -> dict[str, Any]:
        """Extract positive and negated canonical symptom slugs from free-text input."""
        if not text or not text.strip():
            return {"matched_symptoms": [], "negated_symptoms": [], "matched_details": []}

        matched: list[str] = []
        negated: list[str] = []
        matched_set: set[str] = set()
        negated_set: set[str] = set()
        details: list[dict[str, Any]] = []

        clauses = [c.strip() for c in CLAUSE_SPLIT_REGEX.split(text) if c.strip()]
        for clause in clauses:
            # Handle "no appetite" explicitly as positive loss_of_appetite rather than negated appetite
            normalized_clause = re.sub(r"\bno\s+appetite\b", "loss of appetite", clause, flags=re.IGNORECASE)
            used_spans: list[tuple[int, int]] = []

            for pattern, phrase, slug in self._phrase_patterns:
                for m in pattern.finditer(normalized_clause):
                    start, end = m.start(), m.end()
                    if any(not (end <= s or start >= e) for s, e in used_spans):
                        continue
                    used_spans.append((start, end))
                    is_neg = self._is_negated_at(normalized_clause, start)
                    if is_neg:
                        for exp_slug in NEGATION_EXPANSIONS.get(slug, [slug]):
                            if exp_slug in self.valid_slugs and exp_slug not in negated_set:
                                negated_set.add(exp_slug)
                                negated.append(exp_slug)
                    else:
                        if slug not in matched_set:
                            matched_set.add(slug)
                            matched.append(slug)
                            details.append({"slug": slug, "label": self.slug_to_label.get(slug, slug), "via": phrase})

            # Fuzzy fallback for misspellings on uncovered parts of the clause
            for slug, is_neg in self._fuzzy_match_clause(normalized_clause, used_spans):
                if is_neg:
                    for exp_slug in NEGATION_EXPANSIONS.get(slug, [slug]):
                        if exp_slug in self.valid_slugs and exp_slug not in negated_set:
                            negated_set.add(exp_slug)
                            negated.append(exp_slug)
                else:
                    if slug not in matched_set and slug not in negated_set:
                        matched_set.add(slug)
                        matched.append(slug)
                        details.append({"slug": slug, "label": self.slug_to_label.get(slug, slug), "via": "fuzzy"})

        # Remove any symptom from positive matches if explicitly negated elsewhere in the same text.
        matched = [s for s in matched if s not in negated_set]
        details = [d for d in details if d["slug"] not in negated_set]

        return {
            "matched_symptoms": matched,
            "negated_symptoms": negated,
            "matched_details": details,
        }
