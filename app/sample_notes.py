"""Synthetic clinical notes shared by the pytest suite and demo.py."""

import re

# Specialties that are NOT among the 13 trained classes.
# (Dermatology had too few samples and was dropped by the >=30 filter.)
OUT_OF_SCOPE_LABELS = {"Dermatology"}

SAMPLES = [
    {
        "id": 1,
        "label": "Cardiovascular / Pulmonary",
        "text": (
            "SUBJECTIVE: A 64-year-old male presents with substernal chest pressure "
            "radiating to the left jaw for 45 minutes, accompanied by diaphoresis. "
            "OBJECTIVE: ECG shows 2mm ST-segment elevation in leads V2–V4. Troponin I "
            "is elevated at 1.8 ng/mL. PLAN: Emergent cardiac catheterization and "
            "loading dose of aspirin and ticagrelor."
        ),
    },
    {
        "id": 2,
        "label": "Orthopedic",
        "text": (
            "PREOPERATIVE DIAGNOSIS: Right medial meniscus tear. PROCEDURE: Right knee "
            "arthroscopy with partial medial meniscectomy. FINDINGS: Complex horizontal "
            "cleavage tear of the posterior horn of the medial meniscus. Debrided back "
            "to a stable rim using a mechanical shaver."
        ),
    },
    {
        "id": 3,
        "label": "Neurology",
        "text": (
            "HISTORY: A 38-year-old female reports recurrent, throbbing unilateral "
            "headaches preceded by visual scintillating scotomas and photophobia. "
            "EXAM: Cranial nerves II–XII grossly intact. Motor strength 5/5 throughout. "
            "ASSESSMENT: Migraine with aura. Prescribed sumatriptan 50 mg PRN."
        ),
    },
    {
        "id": 4,
        "label": "Gastroenterology",
        "text": (
            "CHIEF COMPLAINT: Progressive epigastric burning and early satiety. "
            "PROCEDURE: Esophagogastroduodenoscopy (EGD). IMPRESSION: Mild erythematous "
            "gastritis in the antrum; biopsy obtained to rule out H. pylori. No "
            "esophageal varices or ulcers noted."
        ),
    },
    {
        "id": 5,
        "label": "Dermatology",  # out of scope: not one of the 13 trained classes
        "text": (
            "REASON FOR VISIT: Annual skin check and evaluation of an asymmetric "
            "pigmented lesion on the left upper back. EXAM: 6 mm irregular dark brown "
            "macule with notched borders. PROCEDURE: Shave biopsy performed and sent to "
            "dermatopathology to rule out atypical nevus versus melanoma."
        ),
    },
    {
        "id": 6,
        "label": "Urology",
        "text": (
            "CHIEF COMPLAINT: Left flank pain radiating to the groin with gross "
            "hematuria. IMAGING: Non-contrast CT abdomen/pelvis demonstrates a 4 mm "
            "obstructing calculus at the left ureterovesical junction with mild "
            "hydronephrosis. PLAN: Tamsulosin, hydration, and pain control."
        ),
    },
    {
        "id": 7,
        "label": "Obstetrics / Gynecology",
        "text": (
            "INDICATION: 29-year-old G2P1 at 39 weeks gestation admitted in active "
            "labor. DELIVERY: Spontaneous vaginal delivery of a viable female infant "
            "over an intact perineum. Apgars 8 and 9 at 1 and 5 minutes. Placenta "
            "delivered intact."
        ),
    },
    {
        "id": 8,
        "label": "ENT - Otolaryngology",
        "text": (
            "HISTORY: A 52-year-old male presents with hoarseness lasting 6 weeks and "
            "mild dysphagia. EXAM: Flexible fiberoptic laryngoscopy reveals bilateral "
            "vocal fold erythema and a small sessile polyp on the right true vocal "
            "cord. PLAN: Voice rest and proton pump inhibitor trial."
        ),
    },
    {
        "id": 9,
        "label": "Ophthalmology",
        "text": (
            "CHIEF COMPLAINT: Blurry vision and glare while driving at night. EXAM: "
            "Visual acuity 20/50 OD, 20/40 OS. Slit-lamp examination reveals 2+ nuclear "
            "sclerotic cataracts bilaterally. Intraocular pressures 14 mmHg OU. PLAN: "
            "Discussed phacoemulsification with intraocular lens implantation."
        ),
    },
    {
        "id": 10,
        "label": "Psychiatry / Psychology",
        "text": (
            "SUBJECTIVE: A 26-year-old female reports persistent depressed mood, "
            "anhedonia, hypersomnia, and difficulty concentrating over the past 3 "
            "months. Denies suicidal ideation or manic episodes. ASSESSMENT: Major "
            "depressive disorder, single episode, moderate. Initiated sertraline 50 mg "
            "daily."
        ),
    },
]

# Samples whose true label is one of the 13 trained classes
IN_SCOPE = [s for s in SAMPLES if s["label"] not in OUT_OF_SCOPE_LABELS]

_HEADER_RE = re.compile(r"\b[A-Z][A-Z /&-]{2,}:\s*")


def strip_headers(text: str) -> str:
    """Remove ALL-CAPS section headers such as 'SUBJECTIVE:' or 'PREOPERATIVE DIAGNOSIS:'."""
    return _HEADER_RE.sub("", text)
