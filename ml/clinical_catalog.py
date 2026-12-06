"""Clinical taxonomy, canonical name cleanup, symptom catalog, and augmented disease profiles."""

from __future__ import annotations

import re
from typing import Any

CATEGORIES = [
    "Day-to-Day & Common",
    "Oncology (Cancer)",
    "Brain & Neurological",
    "Infectious & Tropical",
    "Chronic, Metabolic & Organ",
]

BODY_SYSTEMS = [
    "Neurological & Head",
    "Respiratory & Chest",
    "Digestive & Abdominal",
    "Skin, Breast & Lymphatic",
    "Musculoskeletal",
    "Systemic & General",
    "Urinary & Reproductive",
    "Eyes, Ears, Nose & Throat",
]

# Unify messy or duplicate raw symptom names from Training.csv into clean canonical slugs.
RAW_SYMPTOM_CANONICAL_MAP: dict[str, str] = {
    "spotting_urination": "spotting_urination",
    "foul_smell_of_urine": "foul_smell_of_urine",
    "dischromic_patches": "dischromic_patches",
    "fluid_overload_1": "fluid_overload",
    "blood_in_sputum": "coughing_up_blood",
    "bloody_stool": "blood_in_stool",
    "weakness_of_one_body_side": "unilateral_weakness",
    "palpitations": "heart_palpitations",
    "congestion": "nasal_congestion",
    "sinus_pressure": "facial_sinus_pressure",
    "bruising": "easy_bruising",
    "unsteadiness": "gait_imbalance",
    "cold_hands_and_feets": "cold_hands_and_feet",
    "swollen_extremeties": "swollen_extremities",
    "toxic_look_typhos": "toxic_look_typhos",
}


def normalize_symptom_slug(raw: str) -> str:
    """Normalize raw CSV column header into a canonical snake_case symptom slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(raw).strip().lower()).strip("_")
    return RAW_SYMPTOM_CANONICAL_MAP.get(slug, slug)


# Canonical cleanup for all 41 diseases in the public Training.csv / MasterData CSVs.
DISEASE_NAME_CLEANUP: dict[str, str] = {
    "(vertigo) paroymsal  positional vertigo": "Benign Paroxysmal Positional Vertigo",
    "(vertigo) paroymsal positional vertigo": "Benign Paroxysmal Positional Vertigo",
    "aids": "AIDS",
    "acne": "Acne",
    "alcoholic hepatitis": "Alcoholic Hepatitis",
    "allergy": "Allergy",
    "arthritis": "Arthritis",
    "bronchial asthma": "Bronchial Asthma",
    "cervical spondylosis": "Cervical Spondylosis",
    "chicken pox": "Chicken Pox",
    "chronic cholestasis": "Chronic Cholestasis",
    "common cold": "Common Cold",
    "dengue": "Dengue",
    "diabetes": "Type 2 Diabetes",
    "dimorphic hemmorhoids(piles)": "Hemorrhoids (Piles)",
    "dimorphic hemorrhoids(piles)": "Hemorrhoids (Piles)",
    "drug reaction": "Drug Reaction",
    "fungal infection": "Fungal Infection",
    "gerd": "GERD",
    "gastroenteritis": "Gastroenteritis",
    "heart attack": "Heart Attack",
    "hepatitis a": "Hepatitis A",
    "hepatitis b": "Hepatitis B",
    "hepatitis c": "Hepatitis C",
    "hepatitis d": "Hepatitis D",
    "hepatitis e": "Hepatitis E",
    "hypertension": "Hypertension",
    "hyperthyroidism": "Hyperthyroidism",
    "hypoglycemia": "Hypoglycemia",
    "hypothyroidism": "Hypothyroidism",
    "impetigo": "Impetigo",
    "jaundice": "Jaundice",
    "malaria": "Malaria",
    "migraine": "Migraine",
    "osteoarthristis": "Osteoarthritis",
    "osteoarthritis": "Osteoarthritis",
    "paralysis (brain hemorrhage)": "Brain Hemorrhage (Intracerebral)",
    "peptic ulcer diseae": "Peptic Ulcer Disease",
    "peptic ulcer disease": "Peptic Ulcer Disease",
    "pneumonia": "Pneumonia",
    "psoriasis": "Psoriasis",
    "tuberculosis": "Tuberculosis",
    "typhoid": "Typhoid",
    "urinary tract infection": "Urinary Tract Infection",
    "varicose veins": "Varicose Veins",
}


def normalize_disease_name(raw: str) -> str:
    """Clean raw disease label from CSVs into canonical display name."""
    cleaned = re.sub(r"\s+", " ", str(raw).strip())
    key = cleaned.lower()
    if key in DISEASE_NAME_CLEANUP:
        return DISEASE_NAME_CLEANUP[key]
    return cleaned


# Metadata for the 41 base public diseases (category, urgency_level, specialist, fallback description/precautions).
BASE_DISEASE_METADATA: dict[str, dict[str, Any]] = {
    "Common Cold": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "General Physician",
    },
    "Allergy": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "Allergist / General Physician",
    },
    "GERD": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "Gastroenterologist / General Physician",
    },
    "Fungal Infection": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "Dermatologist / General Physician",
    },
    "Acne": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "Dermatologist",
    },
    "Gastroenteritis": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "General Physician / Gastroenterologist",
    },
    "Urinary Tract Infection": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "General Physician / Urologist",
    },
    "Peptic Ulcer Disease": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "Gastroenterologist",
    },
    "Hemorrhoids (Piles)": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "Gastroenterologist / Proctologist",
    },
    "Drug Reaction": {
        "category": "Day-to-Day & Common",
        "urgency_level": "urgent_specialist",
        "specialist": "General Physician / Emergency Care",
    },
    "Migraine": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist",
    },
    "Brain Hemorrhage (Intracerebral)": {
        "category": "Brain & Neurological",
        "urgency_level": "emergency",
        "specialist": "Emergency Medicine / Neurologist",
    },
    "Cervical Spondylosis": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist / Orthopedic Specialist",
    },
    "Benign Paroxysmal Positional Vertigo": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "ENT Specialist / Neurologist",
    },
    "Malaria": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Infectious Disease Specialist / Internal Medicine",
    },
    "Dengue": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Internal Medicine / Infectious Disease",
    },
    "Typhoid": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Internal Medicine / Infectious Disease",
    },
    "Tuberculosis": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Pulmonologist / Infectious Disease",
    },
    "Chicken Pox": {
        "category": "Infectious & Tropical",
        "urgency_level": "schedule_doctor",
        "specialist": "General Physician",
    },
    "Pneumonia": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Pulmonologist / Internal Medicine",
    },
    "Hepatitis A": {
        "category": "Infectious & Tropical",
        "urgency_level": "schedule_doctor",
        "specialist": "Hepatologist / Gastroenterologist",
    },
    "Hepatitis B": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Hepatologist / Infectious Disease",
    },
    "Hepatitis C": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Hepatologist / Infectious Disease",
    },
    "Hepatitis D": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Hepatologist",
    },
    "Hepatitis E": {
        "category": "Infectious & Tropical",
        "urgency_level": "schedule_doctor",
        "specialist": "Hepatologist / Gastroenterologist",
    },
    "Alcoholic Hepatitis": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "urgent_specialist",
        "specialist": "Hepatologist / Gastroenterologist",
    },
    "AIDS": {
        "category": "Infectious & Tropical",
        "urgency_level": "urgent_specialist",
        "specialist": "Infectious Disease Specialist",
    },
    "Impetigo": {
        "category": "Infectious & Tropical",
        "urgency_level": "schedule_doctor",
        "specialist": "Dermatologist / General Physician",
    },
    "Type 2 Diabetes": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Endocrinologist / Internal Medicine",
    },
    "Hypertension": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Cardiologist / Internal Medicine",
    },
    "Hypoglycemia": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "urgent_specialist",
        "specialist": "Endocrinologist / Emergency Care",
    },
    "Hypothyroidism": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Endocrinologist",
    },
    "Hyperthyroidism": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Endocrinologist",
    },
    "Bronchial Asthma": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Pulmonologist",
    },
    "Heart Attack": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "emergency",
        "specialist": "Emergency Medicine / Cardiologist",
    },
    "Jaundice": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Gastroenterologist / Hepatologist",
    },
    "Chronic Cholestasis": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Hepatologist / Gastroenterologist",
    },
    "Osteoarthritis": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Orthopedic Specialist / Rheumatologist",
    },
    "Arthritis": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Rheumatologist",
    },
    "Psoriasis": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "schedule_doctor",
        "specialist": "Dermatologist",
    },
    "Varicose Veins": {
        "category": "Chronic, Metabolic & Organ",
        "urgency_level": "routine_self_care",
        "specialist": "Vascular Specialist / General Physician",
    },
}


# Newly added symptoms expanding the public dataset for Oncology, Brain/Neurological, and Day-to-Day care.
AUGMENTED_SYMPTOMS: dict[str, dict[str, Any]] = {
    # Neurological & Head
    "seizures": {"label": "Seizures / Convulsions", "system": "Neurological & Head", "severity": 7},
    "morning_headache": {"label": "Morning Worsening Headache", "system": "Neurological & Head", "severity": 6},
    "unilateral_weakness": {"label": "One-Sided Body Weakness", "system": "Neurological & Head", "severity": 7},
    "facial_droop": {"label": "Facial Droop / Asymmetry", "system": "Neurological & Head", "severity": 7},
    "numbness_or_tingling": {"label": "Numbness or Tingling in Limbs", "system": "Neurological & Head", "severity": 5},
    "photophobia": {"label": "Sensitivity to Light (Photophobia)", "system": "Neurological & Head", "severity": 5},
    "memory_loss": {"label": "Progressive Memory Loss", "system": "Neurological & Head", "severity": 6},
    "resting_tremor": {"label": "Resting Hand/Limb Tremor", "system": "Neurological & Head", "severity": 5},
    "muscle_rigidity": {"label": "Muscle Rigidity / Stiffness", "system": "Neurological & Head", "severity": 5},
    "slowness_of_movement": {"label": "Slowness of Movement (Bradykinesia)", "system": "Neurological & Head", "severity": 5},
    "gait_imbalance": {"label": "Gait Imbalance / Unsteadiness", "system": "Neurological & Head", "severity": 5},
    "double_vision": {"label": "Double Vision (Diplopia)", "system": "Eyes, Ears, Nose & Throat", "severity": 6},
    "ear_ringing_tinnitus": {"label": "Ringing in Ears (Tinnitus)", "system": "Eyes, Ears, Nose & Throat", "severity": 3},
    "fainting_syncope": {"label": "Fainting / Loss of Consciousness", "system": "Neurological & Head", "severity": 6},
    "confusion_disorientation": {"label": "Confusion or Disorientation", "system": "Neurological & Head", "severity": 6},
    "difficulty_speaking_aphasia": {"label": "Difficulty Speaking / Finding Words", "system": "Neurological & Head", "severity": 7},
    "eye_tearing_unilateral": {"label": "One-Sided Eye Tearing", "system": "Eyes, Ears, Nose & Throat", "severity": 4},
    "noise_sensitivity": {"label": "Sensitivity to Noise", "system": "Neurological & Head", "severity": 4},
    # Oncology
    "coughing_up_blood": {"label": "Coughing Up Blood (Hemoptysis)", "system": "Respiratory & Chest", "severity": 7},
    "blood_in_stool": {"label": "Blood in Stool / Rectal Bleeding", "system": "Digestive & Abdominal", "severity": 7},
    "blood_in_urine": {"label": "Blood in Urine (Hematuria)", "system": "Urinary & Reproductive", "severity": 7},
    "breast_lump": {"label": "Breast Lump or Thickening", "system": "Skin, Breast & Lymphatic", "severity": 7},
    "nipple_discharge": {"label": "Nipple Discharge or Retraction", "system": "Skin, Breast & Lymphatic", "severity": 6},
    "painless_lymph_node_swelling": {"label": "Painless Swollen Lymph Nodes", "system": "Skin, Breast & Lymphatic", "severity": 6},
    "night_sweats": {"label": "Drenching Night Sweats", "system": "Systemic & General", "severity": 5},
    "easy_bruising": {"label": "Easy Bruising", "system": "Skin, Breast & Lymphatic", "severity": 5},
    "frequent_bleeding_gums_nose": {"label": "Frequent Nosebleeds or Bleeding Gums", "system": "Systemic & General", "severity": 6},
    "difficulty_swallowing": {"label": "Difficulty Swallowing (Dysphagia)", "system": "Digestive & Abdominal", "severity": 6},
    "early_satiety": {"label": "Feeling Full Quickly (Early Satiety)", "system": "Digestive & Abdominal", "severity": 5},
    "changing_skin_mole": {"label": "Changing or Asymmetric Skin Mole", "system": "Skin, Breast & Lymphatic", "severity": 6},
    "hoarseness": {"label": "Persistent Hoarse Voice", "system": "Eyes, Ears, Nose & Throat", "severity": 5},
    "persistent_change_in_bowel_habits": {"label": "Persistent Change in Bowel Habits", "system": "Digestive & Abdominal", "severity": 6},
    "bone_pain": {"label": "Deep Bone Pain", "system": "Musculoskeletal", "severity": 6},
    "unexplained_lump": {"label": "Unexplained Skin or Soft-Tissue Lump", "system": "Skin, Breast & Lymphatic", "severity": 6},
    "pelvic_pain": {"label": "Pelvic Pain or Pressure", "system": "Urinary & Reproductive", "severity": 5},
    # Day-to-Day & General
    "sore_throat": {"label": "Sore Throat", "system": "Eyes, Ears, Nose & Throat", "severity": 3},
    "nasal_congestion": {"label": "Nasal Congestion / Stuffy Nose", "system": "Eyes, Ears, Nose & Throat", "severity": 2},
    "facial_sinus_pressure": {"label": "Facial or Sinus Pressure", "system": "Eyes, Ears, Nose & Throat", "severity": 3},
    "dry_cough": {"label": "Dry Persistent Cough", "system": "Respiratory & Chest", "severity": 3},
    "body_aches": {"label": "Widespread Body Aches", "system": "Musculoskeletal", "severity": 3},
    "heart_palpitations": {"label": "Heart Palpitations / Racing Heart", "system": "Respiratory & Chest", "severity": 5},
    "chest_tightness": {"label": "Chest Tightness", "system": "Respiratory & Chest", "severity": 5},
    "pale_skin": {"label": "Pale Skin (Pallor)", "system": "Skin, Breast & Lymphatic", "severity": 4},
    "sleep_disturbance": {"label": "Sleep Disturbance / Insomnia", "system": "Systemic & General", "severity": 3},
    "altered_taste": {"label": "Loss or Alteration of Taste", "system": "Eyes, Ears, Nose & Throat", "severity": 3},
}


# 25 augmented clinical conditions across Oncology (10), Brain & Neurological (10), and Day-to-Day (5).
AUGMENTED_DISEASES: dict[str, dict[str, Any]] = {
    # ==================== ONCOLOGY (CANCER) — 10 ====================
    "Brain Tumor (Intracranial Neoplasm)": {
        "category": "Oncology (Cancer)",
        "secondary_tag": "Brain & Neurological",
        "urgency_level": "urgent_specialist",
        "specialist": "Neuro-Oncologist / Neurologist",
        "description": (
            "An abnormal growth of cells inside the brain or skull that increases intracranial pressure "
            "or disrupts nearby neural pathways. Symptoms often progress over weeks to months and require "
            "neuroimaging (MRI/CT) for accurate evaluation."
        ),
        "precautions": [
            "Seek prompt neurological evaluation and brain imaging (MRI/CT)",
            "Go to emergency care immediately if new seizures or sudden weakness occur",
            "Track headache timing, vision changes, and balance episodes in a symptom log",
            "Avoid driving until seizures or visual disturbances are medically evaluated",
        ],
        "core_symptoms": {
            "morning_headache": 0.88,
            "seizures": 0.76,
            "vomiting": 0.74,
            "blurred_and_distorted_vision": 0.76,
            "gait_imbalance": 0.74,
        },
        "secondary_symptoms": {
            "confusion_disorientation": 0.48,
            "memory_loss": 0.42,
            "double_vision": 0.44,
            "unilateral_weakness": 0.36,
            "fatigue": 0.40,
            "headache": 0.55,
        },
    },
    "Lung Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Oncologist / Pulmonologist",
        "description": (
            "A malignant tumor originating in the airways or lung parenchyma. Persistent cough, coughing up "
            "blood, unexplained weight loss, and chest discomfort warrant prompt chest imaging and specialist workup."
        ),
        "precautions": [
            "Schedule an urgent evaluation with a pulmonologist or physician for chest imaging (CT/X-ray)",
            "Report any coughing up of blood immediately for prompt diagnostic bronchoscopy or workup",
            "Avoid smoking and secondhand smoke exposure completely",
            "Monitor breathing difficulty and seek urgent care if shortness of breath worsens rapidly",
        ],
        "core_symptoms": {
            "cough": 0.90,
            "coughing_up_blood": 0.82,
            "weight_loss": 0.84,
            "breathlessness": 0.80,
            "chest_pain": 0.76,
        },
        "secondary_symptoms": {
            "hoarseness": 0.46,
            "fatigue": 0.52,
            "loss_of_appetite": 0.48,
            "rusty_sputum": 0.32,
            "dry_cough": 0.35,
        },
    },
    "Colorectal Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Gastroenterologist / Oncologist",
        "description": (
            "Cancer arising in the colon or rectum, often presenting with persistent changes in bowel habits, "
            "rectal bleeding or blood in stool, abdominal cramping, unexplained weight loss, and anemia-related fatigue."
        ),
        "precautions": [
            "Arrange prompt gastroenterology consultation for diagnostic colonoscopy",
            "Do not attribute persistent rectal bleeding solely to hemorrhoids without medical confirmation",
            "Request a complete blood count (CBC) to check for iron-deficiency anemia",
            "Maintain hydration and note stool color, caliber, and frequency changes",
        ],
        "core_symptoms": {
            "blood_in_stool": 0.88,
            "persistent_change_in_bowel_habits": 0.86,
            "weight_loss": 0.80,
            "abdominal_pain": 0.78,
            "fatigue": 0.74,
        },
        "secondary_symptoms": {
            "constipation": 0.44,
            "diarrhoea": 0.42,
            "pale_skin": 0.46,
            "cramps": 0.40,
            "loss_of_appetite": 0.38,
        },
    },
    "Breast Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Breast Specialist / Oncologist",
        "description": (
            "A malignancy developing in breast tissue, most commonly first noticed as a painless breast lump, "
            "nipple discharge or retraction, skin dimpling, or swollen underarm lymph nodes."
        ),
        "precautions": [
            "Schedule prompt diagnostic mammography and breast ultrasound with a clinician",
            "Have any new or persistent breast lump or nipple discharge evaluated via biopsy if indicated",
            "Note any changes in breast skin texture, symmetry, or underarm swelling",
            "Share family history of breast or ovarian cancer with your specialist",
        ],
        "core_symptoms": {
            "breast_lump": 0.94,
            "nipple_discharge": 0.78,
            "painless_lymph_node_swelling": 0.76,
            "swelled_lymph_nodes": 0.72,
        },
        "secondary_symptoms": {
            "weight_loss": 0.38,
            "fatigue": 0.44,
            "skin_rash": 0.34,
            "bone_pain": 0.30,
            "unexplained_lump": 0.42,
        },
    },
    "Leukemia": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Hematologist / Oncologist",
        "description": (
            "Cancer of blood-forming tissues in the bone marrow that impairs healthy red blood cells, white "
            "blood cells, and platelets, causing easy bruising, frequent bleeding, bone pain, night sweats, and severe fatigue."
        ),
        "precautions": [
            "Obtain an urgent complete blood count (CBC) with peripheral blood smear",
            "Consult a hematologist promptly for abnormal blood counts or unexplained bleeding",
            "Avoid aspirin or NSAIDs without medical advice if bruising or bleeding easily",
            "Seek immediate care for high fever or signs of serious infection",
        ],
        "core_symptoms": {
            "easy_bruising": 0.88,
            "frequent_bleeding_gums_nose": 0.84,
            "fatigue": 0.86,
            "bone_pain": 0.78,
            "night_sweats": 0.76,
        },
        "secondary_symptoms": {
            "high_fever": 0.46,
            "weight_loss": 0.48,
            "pale_skin": 0.52,
            "swelled_lymph_nodes": 0.44,
            "red_spots_over_body": 0.32,
        },
    },
    "Lymphoma": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Hematologist / Oncologist",
        "description": (
            "A cancer of the lymphatic system (Hodgkin or Non-Hodgkin lymphoma) classically characterized by "
            "painless enlarged lymph nodes in the neck, armpit, or groin alongside 'B symptoms' such as drenching night sweats, fevers, and weight loss."
        ),
        "precautions": [
            "Seek prompt evaluation for painless lymph nodes persisting more than 2–4 weeks",
            "Discuss blood tests, imaging (CT/PET), and excisional lymph node biopsy with a specialist",
            "Keep track of fever patterns, night sweats, and unintentional weight loss",
            "Avoid self-medicating persistent swelling with over-the-counter remedies",
        ],
        "core_symptoms": {
            "painless_lymph_node_swelling": 0.92,
            "swelled_lymph_nodes": 0.88,
            "night_sweats": 0.84,
            "weight_loss": 0.80,
            "high_fever": 0.72,
        },
        "secondary_symptoms": {
            "itching": 0.48,
            "fatigue": 0.54,
            "breathlessness": 0.36,
            "loss_of_appetite": 0.42,
        },
    },
    "Pancreatic Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Gastroenterologist / Oncologist",
        "description": (
            "Malignancy of the pancreas that frequently presents with painless jaundice (yellowing skin and eyes), "
            "dark urine, upper abdominal pain radiating to the back, loss of appetite, and substantial unexplained weight loss."
        ),
        "precautions": [
            "Seek prompt medical workup with liver function tests and abdominal CT/MRI imaging",
            "Report new-onset painless jaundice or pale stools urgently",
            "Maintain small, easily digestible meals and monitor weight closely",
            "Avoid alcohol and smoking completely while undergoing evaluation",
        ],
        "core_symptoms": {
            "yellowish_skin": 0.86,
            "yellowing_of_eyes": 0.84,
            "dark_urine": 0.80,
            "weight_loss": 0.86,
            "abdominal_pain": 0.82,
            "back_pain": 0.74,
        },
        "secondary_symptoms": {
            "loss_of_appetite": 0.54,
            "nausea": 0.44,
            "fatigue": 0.50,
            "itching": 0.36,
        },
    },
    "Stomach (Gastric) Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Gastroenterologist / Oncologist",
        "description": (
            "Cancer developing in the stomach lining, presenting with early fullness after small meals, "
            "difficulty swallowing, persistent upper abdominal pain, indigestion, unintentional weight loss, and occasional GI bleeding."
        ),
        "precautions": [
            "Schedule an upper GI endoscopy (EGD) with a gastroenterologist promptly",
            "Do not mask progressive swallowing trouble or weight loss with long-term antacids alone",
            "Seek urgent medical care for black tarry stools or vomiting blood",
            "Eat smaller, frequent nutrient-dense meals until evaluated",
        ],
        "core_symptoms": {
            "early_satiety": 0.88,
            "difficulty_swallowing": 0.80,
            "weight_loss": 0.84,
            "stomach_pain": 0.78,
            "indigestion": 0.76,
        },
        "secondary_symptoms": {
            "nausea": 0.48,
            "vomiting": 0.44,
            "loss_of_appetite": 0.54,
            "blood_in_stool": 0.36,
            "fatigue": 0.46,
        },
    },
    "Melanoma (Skin Cancer)": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Dermatologist / Surgical Oncologist",
        "description": (
            "A serious form of skin cancer arising from pigment-producing melanocytes, typically marked by an "
            "evolving, asymmetric, multi-colored, or irregular skin mole or pigmented lesion."
        ),
        "precautions": [
            "Book an urgent dermatology exam with dermoscopy for any changing or asymmetric mole",
            "Avoid scratching, picking, or attempting home removal of suspicious lesions",
            "Use broad-spectrum SPF 30+ sunscreen and protective clothing daily",
            "Monitor nearby lymph nodes for any new firm or painless swelling",
        ],
        "core_symptoms": {
            "changing_skin_mole": 0.95,
            "unexplained_lump": 0.76,
            "skin_rash": 0.62,
            "itching": 0.70,
        },
        "secondary_symptoms": {
            "painless_lymph_node_swelling": 0.40,
            "fatigue": 0.32,
            "weight_loss": 0.28,
            "dischromic_patches": 0.45,
        },
    },
    "Bladder Cancer": {
        "category": "Oncology (Cancer)",
        "urgency_level": "urgent_specialist",
        "specialist": "Urologist / Oncologist",
        "description": (
            "Malignancy of the urinary bladder lining whose hallmark symptom is painless visible or microscopic "
            "blood in the urine, often accompanied by urinary urgency, frequency, or pelvic/lower back discomfort."
        ),
        "precautions": [
            "Seek prompt urological evaluation including urinalysis, ultrasound/CT, and cystoscopy",
            "Never ignore visible blood in urine even if it stops spontaneously",
            "Stop smoking and minimize occupational chemical exposures",
            "Stay well hydrated and track urinary symptoms carefully",
        ],
        "core_symptoms": {
            "blood_in_urine": 0.94,
            "continuous_feel_of_urine": 0.78,
            "pelvic_pain": 0.76,
            "burning_micturition": 0.72,
        },
        "secondary_symptoms": {
            "back_pain": 0.44,
            "weight_loss": 0.42,
            "fatigue": 0.40,
            "bladder_discomfort": 0.50,
        },
    },
    # ==================== BRAIN & NEUROLOGICAL — 10 ====================
    "Ischemic Stroke / TIA": {
        "category": "Brain & Neurological",
        "urgency_level": "emergency",
        "specialist": "Emergency Medicine / Stroke Neurologist",
        "description": (
            "A medical emergency caused by interrupted blood flow to part of the brain (or temporary blockage in a TIA). "
            "Classic FAST warning signs include sudden facial droop, one-sided arm/leg weakness, and slurred or impaired speech."
        ),
        "precautions": [
            "CALL EMERGENCY SERVICES IMMEDIATELY — time-critical clot-busting therapy depends on rapid arrival",
            "Note the exact time symptoms were last seen normal for the emergency stroke team",
            "Do NOT drive yourself or take aspirin before emergency brain CT imaging rules out bleeding",
            "Keep the person calm, seated or lying safely on their side, with nothing by mouth",
        ],
        "core_symptoms": {
            "unilateral_weakness": 0.92,
            "facial_droop": 0.88,
            "slurred_speech": 0.88,
            "difficulty_speaking_aphasia": 0.82,
            "gait_imbalance": 0.74,
        },
        "secondary_symptoms": {
            "dizziness": 0.46,
            "confusion_disorientation": 0.48,
            "blurred_and_distorted_vision": 0.42,
            "headache": 0.34,
            "numbness_or_tingling": 0.45,
        },
    },
    "Meningitis": {
        "category": "Brain & Neurological",
        "urgency_level": "emergency",
        "specialist": "Emergency Medicine / Neurologist",
        "description": (
            "Acute inflammation of the protective membranes (meninges) covering the brain and spinal cord, "
            "typically due to bacterial or viral infection. Characterized by high fever, severe headache, stiff neck, and light sensitivity."
        ),
        "precautions": [
            "Seek immediate emergency hospital care — bacterial meningitis can worsen rapidly",
            "Do not delay emergency evaluation waiting for symptoms to improve on their own",
            "Alert clinicians to any rapidly spreading purple/red non-blanching skin rash",
            "Rest in a quiet, dimly lit room while awaiting emergency transport",
        ],
        "core_symptoms": {
            "high_fever": 0.92,
            "stiff_neck": 0.90,
            "headache": 0.90,
            "photophobia": 0.84,
            "vomiting": 0.76,
        },
        "secondary_symptoms": {
            "confusion_disorientation": 0.50,
            "skin_rash": 0.38,
            "lethargy": 0.46,
            "seizures": 0.32,
            "nausea": 0.48,
        },
    },
    "Encephalitis": {
        "category": "Brain & Neurological",
        "urgency_level": "emergency",
        "specialist": "Emergency Medicine / Neurologist",
        "description": (
            "Inflammation of active brain tissue itself, commonly triggered by viral infection or autoimmune reaction, "
            "leading to fever, marked confusion, behavioral changes, seizures, and altered consciousness."
        ),
        "precautions": [
            "Go to the nearest emergency department immediately for urgent neurologic evaluation",
            "Report recent viral illnesses, tick/mosquito bites, or travel history to doctors",
            "Ensure airway safety if confusion, drowsiness, or seizures develop",
            "Early antiviral or immunotherapy significantly improves neurological outcomes",
        ],
        "core_symptoms": {
            "high_fever": 0.88,
            "confusion_disorientation": 0.92,
            "seizures": 0.80,
            "altered_sensorium": 0.84,
            "headache": 0.78,
        },
        "secondary_symptoms": {
            "lethargy": 0.52,
            "difficulty_speaking_aphasia": 0.44,
            "vomiting": 0.40,
            "photophobia": 0.38,
        },
    },
    "Epilepsy (Seizure Disorder)": {
        "category": "Brain & Neurological",
        "urgency_level": "urgent_specialist",
        "specialist": "Neurologist (Epileptologist)",
        "description": (
            "A chronic neurological disorder marked by recurrent unprovoked seizures caused by bursts of abnormal "
            "electrical activity in the brain, sometimes preceded by sensory auras and followed by post-seizure confusion."
        ),
        "precautions": [
            "Consult a neurologist for EEG testing and brain MRI evaluation",
            "Call emergency services if a seizure lasts more than 5 minutes or repeats without recovery",
            "Avoid driving, swimming alone, or working at heights until cleared by a neurologist",
            "Keep a detailed seizure diary including triggers, duration, and recovery time",
        ],
        "core_symptoms": {
            "seizures": 0.96,
            "altered_sensorium": 0.82,
            "fainting_syncope": 0.78,
            "confusion_disorientation": 0.76,
        },
        "secondary_symptoms": {
            "dizziness": 0.42,
            "fatigue": 0.50,
            "headache": 0.44,
            "numbness_or_tingling": 0.36,
        },
    },
    "Parkinson's Disease": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist (Movement Disorder Specialist)",
        "description": (
            "A progressive neurodegenerative movement disorder caused by loss of dopamine-producing brain cells, "
            "resulting in resting tremor, muscle rigidity, slowness of movement (bradykinesia), and postural instability."
        ),
        "precautions": [
            "Schedule a comprehensive evaluation with a neurologist specializing in movement disorders",
            "Engage in supervised physical therapy and balance exercises to reduce fall risk",
            "Review medication options that replenish or mimic brain dopamine",
            "Address sleep disturbances, constipation, and home fall hazards early",
        ],
        "core_symptoms": {
            "resting_tremor": 0.94,
            "muscle_rigidity": 0.88,
            "slowness_of_movement": 0.90,
            "gait_imbalance": 0.84,
        },
        "secondary_symptoms": {
            "slurred_speech": 0.44,
            "sleep_disturbance": 0.48,
            "constipation": 0.40,
            "depression": 0.38,
            "movement_stiffness": 0.52,
        },
    },
    "Alzheimer's Disease / Dementia": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist / Geriatrician",
        "description": (
            "A progressive cognitive neurological condition affecting memory, orientation, language, and reasoning. "
            "Early medical assessment helps rule out reversible causes (vitamin deficiencies, thyroid disorders) and initiate supportive care."
        ),
        "precautions": [
            "Schedule cognitive assessment and blood/neuroimaging workup with a neurologist",
            "Screen for reversible causes of memory decline such as B12 deficiency or hypothyroidism",
            "Establish structured daily routines, written reminders, and medication organizers",
            "Involve family or caregivers early for safety and long-term care planning",
        ],
        "core_symptoms": {
            "memory_loss": 0.95,
            "confusion_disorientation": 0.88,
            "lack_of_concentration": 0.82,
            "mood_swings": 0.74,
        },
        "secondary_symptoms": {
            "irritability": 0.46,
            "depression": 0.44,
            "sleep_disturbance": 0.48,
            "restlessness": 0.40,
            "difficulty_speaking_aphasia": 0.44,
        },
    },
    "Multiple Sclerosis (MS)": {
        "category": "Brain & Neurological",
        "urgency_level": "urgent_specialist",
        "specialist": "Neurologist",
        "description": (
            "An immune-mediated demyelinating disorder of the central nervous system (brain and spinal cord) that "
            "causes fluctuating numbness/tingling, visual disturbances (double or blurred vision), limb weakness, and gait imbalance."
        ),
        "precautions": [
            "Consult a neurologist for brain/spine MRI evaluation and diagnostic workup",
            "Track symptom episodes, duration, and triggers such as heat sensitivity",
            "Avoid overheating and pace physical activity to manage neurological fatigue",
            "Discuss disease-modifying therapies early to reduce relapse frequency",
        ],
        "core_symptoms": {
            "numbness_or_tingling": 0.90,
            "double_vision": 0.82,
            "blurred_and_distorted_vision": 0.78,
            "gait_imbalance": 0.80,
            "muscle_weakness": 0.78,
        },
        "secondary_symptoms": {
            "fatigue": 0.54,
            "dizziness": 0.44,
            "slurred_speech": 0.34,
            "bladder_discomfort": 0.42,
            "loss_of_balance": 0.46,
        },
    },
    "Concussion (Mild Traumatic Brain Injury)": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist / Sports Medicine / Emergency Care",
        "description": (
            "A temporary disruption in brain function following head impact or rapid acceleration-deceleration, "
            "causing headache, dizziness, mental fog, light/noise sensitivity, and ear ringing."
        ),
        "precautions": [
            "Seek medical assessment after any head injury — go to ER immediately for worsening headache or vomiting",
            "Rest both physically and cognitively for the first 24–48 hours, limiting screens",
            "Avoid returning to contact sports or strenuous exertion until medically cleared",
            "Avoid alcohol and sedating medications during early recovery",
        ],
        "core_symptoms": {
            "headache": 0.90,
            "dizziness": 0.86,
            "photophobia": 0.80,
            "noise_sensitivity": 0.82,
            "ear_ringing_tinnitus": 0.74,
        },
        "secondary_symptoms": {
            "confusion_disorientation": 0.52,
            "nausea": 0.46,
            "memory_loss": 0.42,
            "sleep_disturbance": 0.48,
            "fatigue": 0.44,
        },
    },
    "Bell's Palsy": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist / General Physician",
        "description": (
            "Sudden, typically temporary weakness or paralysis of muscles on one side of the face due to inflammation "
            "of the seventh cranial (facial) nerve. Must be promptly distinguished from stroke by a clinician."
        ),
        "precautions": [
            "See a physician promptly (within 72 hours) to rule out stroke and discuss corticosteroid therapy",
            "Protect the affected eye with lubricating drops and an eye patch at night if it cannot close fully",
            "Seek emergency care immediately if arm/leg weakness or slurred speech also develops",
            "Perform gentle facial exercises once advised by your clinician",
        ],
        "core_symptoms": {
            "facial_droop": 0.96,
            "eye_tearing_unilateral": 0.84,
            "altered_taste": 0.80,
            "noise_sensitivity": 0.74,
        },
        "secondary_symptoms": {
            "headache": 0.42,
            "pain_behind_the_eyes": 0.36,
            "dizziness": 0.28,
        },
    },
    "Cluster Headache": {
        "category": "Brain & Neurological",
        "urgency_level": "schedule_doctor",
        "specialist": "Neurologist (Headache Specialist)",
        "description": (
            "A severe primary headache disorder characterized by excruciating, sharp pain centered around or behind "
            "one eye, accompanied by one-sided tearing, eye redness, nasal congestion, and agitation."
        ),
        "precautions": [
            "Consult a neurologist for targeted acute treatments (high-flow oxygen, triptans) and preventive therapy",
            "Avoid known triggers such as alcohol and strong odors during active cluster cycles",
            "Seek urgent medical evaluation if this is your first severe sudden headache to rule out secondary causes",
            "Maintain a consistent sleep schedule to minimize nocturnal attacks",
        ],
        "core_symptoms": {
            "headache": 0.94,
            "pain_behind_the_eyes": 0.92,
            "eye_tearing_unilateral": 0.88,
            "redness_of_eyes": 0.78,
            "restlessness": 0.78,
        },
        "secondary_symptoms": {
            "runny_nose": 0.50,
            "nasal_congestion": 0.48,
            "sweating": 0.42,
            "photophobia": 0.36,
        },
    },
    # ==================== DAY-TO-DAY & COMMON — 5 ====================
    "Influenza (Seasonal Flu)": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "General Physician",
        "description": (
            "An acute viral respiratory illness characterized by sudden-onset high fever, intense body and muscle aches, "
            "chills, dry cough, sore throat, and pronounced fatigue."
        ),
        "precautions": [
            "Rest, hydrate generously, and isolate to avoid spreading the virus to others",
            "Ask a clinician about prescription antiviral medication if within 48 hours of symptom onset",
            "Use fever reducers as appropriate and monitor breathing",
            "Seek urgent care if shortness of breath, chest pain, or persistent high fever develops",
        ],
        "core_symptoms": {
            "high_fever": 0.90,
            "body_aches": 0.90,
            "chills": 0.84,
            "dry_cough": 0.82,
            "fatigue": 0.84,
        },
        "secondary_symptoms": {
            "headache": 0.54,
            "sore_throat": 0.50,
            "nasal_congestion": 0.42,
            "loss_of_appetite": 0.46,
            "shivering": 0.40,
        },
    },
    "Acute Sinusitis": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "General Physician / ENT Specialist",
        "description": (
            "Inflammation of the paranasal sinus cavities, frequently following a viral cold, causing facial pressure "
            "around the cheeks and forehead, nasal congestion, reduced sense of smell, and nasal discharge."
        ),
        "precautions": [
            "Use saline nasal rinses and steam inhalation to relieve sinus congestion",
            "Stay hydrated and apply warm compresses over the forehead and cheeks",
            "See a doctor if symptoms persist beyond 10 days or worsen sharply after initial improvement",
            "Seek prompt care for severe facial swelling, high fever, or vision changes",
        ],
        "core_symptoms": {
            "facial_sinus_pressure": 0.94,
            "nasal_congestion": 0.90,
            "runny_nose": 0.82,
            "headache": 0.80,
            "loss_of_smell": 0.78,
        },
        "secondary_symptoms": {
            "cough": 0.44,
            "throat_irritation": 0.42,
            "mild_fever": 0.40,
            "fatigue": 0.46,
        },
    },
    "Acute Bronchitis": {
        "category": "Day-to-Day & Common",
        "urgency_level": "routine_self_care",
        "specialist": "General Physician / Pulmonologist",
        "description": (
            "Short-term inflammation of the bronchial airways, typically viral, producing a persistent cough with "
            "mucus/phlegm, chest tightness or soreness, mild fever, and throat irritation."
        ),
        "precautions": [
            "Drink warm fluids, use a humidifier, and rest to soothe irritated airways",
            "Avoid smoking, dust, and cold dry air while recovering",
            "Consult a doctor if cough lasts over 3 weeks or high fever develops",
            "Seek prompt care for shortness of breath, wheezing, or coughing up blood",
        ],
        "core_symptoms": {
            "cough": 0.94,
            "phlegm": 0.86,
            "chest_tightness": 0.82,
            "throat_irritation": 0.76,
            "fatigue": 0.76,
        },
        "secondary_symptoms": {
            "mild_fever": 0.46,
            "breathlessness": 0.44,
            "body_aches": 0.38,
            "sore_throat": 0.42,
        },
    },
    "Iron Deficiency Anemia": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "General Physician / Hematologist",
        "description": (
            "A common condition in which low iron stores reduce hemoglobin production, limiting oxygen delivery "
            "and causing pale skin, chronic fatigue, dizziness, shortness of breath on exertion, brittle nails, and cold extremities."
        ),
        "precautions": [
            "Request a complete blood count (CBC) and serum ferritin test to confirm iron deficiency",
            "Identify and address the underlying cause of iron loss before relying solely on supplements",
            "Include iron-rich foods paired with vitamin C to enhance absorption",
            "Follow medical dosing guidance for iron supplements to avoid gastrointestinal side effects",
        ],
        "core_symptoms": {
            "pale_skin": 0.90,
            "fatigue": 0.92,
            "dizziness": 0.80,
            "breathlessness": 0.76,
            "cold_hands_and_feet": 0.76,
        },
        "secondary_symptoms": {
            "heart_palpitations": 0.48,
            "headache": 0.44,
            "brittle_nails": 0.50,
            "weakness_in_limbs": 0.48,
        },
    },
    "Anxiety / Panic Disorder": {
        "category": "Day-to-Day & Common",
        "urgency_level": "schedule_doctor",
        "specialist": "Primary Care / Psychiatrist / Psychologist",
        "description": (
            "A common behavioral health condition that can produce intense physical symptoms including racing heart, "
            "chest tightness, shortness of breath, sweating, tingling hands, and dizziness. Cardiac causes should always be excluded first."
        ),
        "precautions": [
            "Practice slow diaphragmatic breathing and grounding techniques during acute episodes",
            "Seek urgent medical evaluation for first-time chest pain or shortness of breath to rule out heart conditions",
            "Consult a physician or mental health specialist about CBT therapy and evidence-based treatments",
            "Limit caffeine, nicotine, and sleep deprivation which intensify physical anxiety symptoms",
        ],
        "core_symptoms": {
            "anxiety": 0.94,
            "heart_palpitations": 0.88,
            "chest_tightness": 0.82,
            "breathlessness": 0.78,
            "sweating": 0.76,
        },
        "secondary_symptoms": {
            "shivering": 0.46,
            "dizziness": 0.50,
            "numbness_or_tingling": 0.48,
            "restlessness": 0.54,
            "sleep_disturbance": 0.52,
        },
    },
}


# Rule-based body-system categorization for base symptoms coming from Training.csv.
_SYSTEM_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "Neurological & Head",
        (
            "headache", "dizz", "speech", "sensorium", "coma", "concentration",
            "spinning", "balance", "neck", "anxiety", "depression", "irritability",
            "mood", "restless", "lethargy", "weakness_of_one", "unilateral",
            "seizure", "tremor", "rigidity", "memory", "confusion", "photophobia",
            "noise_sensitivity", "fainting", "numbness", "facial_droop", "gait",
            "slowness", "aphasia", "migraine",
        ),
    ),
    (
        "Respiratory & Chest",
        (
            "cough", "breath", "chest", "phlegm", "sputum", "heart", "palpitation",
            "sinus", "throat", "sneezing",
        ),
    ),
    (
        "Eyes, Ears, Nose & Throat",
        (
            "eye", "vision", "visual", "nose", "smell", "ear", "tinnitus",
            "hoarseness", "throat", "tongue", "lips", "taste", "nasal",
        ),
    ),
    (
        "Digestive & Abdominal",
        (
            "stomach", "abdom", "belly", "vomit", "nausea", "diarrhoea",
            "constipation", "acid", "indigestion", "bowel", "stool", "anal",
            "anus", "gas", "appetite", "liver", "yellowish", "swallow", "satiety",
            "alcohol", "hunger",
        ),
    ),
    (
        "Urinary & Reproductive",
        (
            "urin", "bladder", "micturition", "polyuria", "menstruation",
            "pelvic", "extra_marital",
        ),
    ),
    (
        "Skin, Breast & Lymphatic",
        (
            "skin", "itch", "rash", "pimple", "blackhead", "blister", "nail",
            "scurr", "sore", "crust", "patch", "red_spots", "lymph", "breast",
            "nipple", "mole", "bruis", "pale", "lump", "silver_like", "puffy",
            "thyroid", "vein",
        ),
    ),
    (
        "Musculoskeletal",
        (
            "joint", "knee", "hip", "back_pain", "muscle", "walking", "cramps",
            "limb", "bone_pain", "body_aches", "movement_stiffness", "swollen_legs",
            "swollen_extremities", "wasting",
        ),
    ),
]


def infer_body_system(slug: str) -> str:
    """Assign a clinical body-system category to any symptom slug."""
    if slug in AUGMENTED_SYMPTOMS:
        return AUGMENTED_SYMPTOMS[slug]["system"]
    for system, keywords in _SYSTEM_KEYWORDS:
        if any(kw in slug for kw in keywords):
            return system
    return "Systemic & General"


def format_symptom_label(slug: str) -> str:
    """Create a human-readable display label for a symptom slug."""
    if slug in AUGMENTED_SYMPTOMS:
        return AUGMENTED_SYMPTOMS[slug]["label"]
    special_fixes = {
        "spotting_urination": "Spotting During Urination",
        "foul_smell_of_urine": "Foul-Smelling Urine",
        "dischromic_patches": "Discolored Skin Patches",
        "blurred_and_distorted_vision": "Blurred / Distorted Vision",
        "cold_hands_and_feet": "Cold Hands and Feet",
        "swollen_extremities": "Swollen Extremities",
        "toxic_look_typhos": "Toxic / Severely Ill Appearance",
        "burning_micturition": "Burning Urination",
        "polyuria": "Frequent Excess Urination (Polyuria)",
        "altered_sensorium": "Altered Mental State / Consciousness",
        "diarrhoea": "Diarrhea",
        "phlegm": "Phlegm / Mucus",
        "scurring": "Skin Scarring",
    }
    if slug in special_fixes:
        return special_fixes[slug]
    return slug.replace("_", " ").title()


def infer_default_severity(slug: str) -> int:
    """Return a 1-7 clinical severity score when symptom_severity.csv is unavailable."""
    if slug in AUGMENTED_SYMPTOMS:
        return int(AUGMENTED_SYMPTOMS[slug]["severity"])
    high_terms = ("coma", "bleeding", "acute_liver", "chest_pain", "high_fever", "breathlessness", "slurred_speech", "stiff_neck", "altered_sensorium")
    med_terms = ("fever", "pain", "vomiting", "swollen", "yellow", "weakness", "dizziness", "vision", "palpitation")
    if any(t in slug for t in high_terms):
        return 6
    if any(t in slug for t in med_terms):
        return 4
    return 3
