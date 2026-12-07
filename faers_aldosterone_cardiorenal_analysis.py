"""Pillar 2: Official FDA FAERS Quarterly ASCII (2025Q3-2026Q3) Head-to-Head Aldosterone
Synthase Inhibitor vs. Mineralocorticoid Receptor Antagonist & Dual CYP11B1/B2 Control
Forensics, plus Section-Scoped 2026 DailyMed SPL XML & Drugs@FDA Audit.

Executes:
1. Embedded production unit-test suite exercising the exact streaming ZIP reader on synthetic
   multi-quarter FAERS archives ($-delimited DEMO/DRUG/INDI/REAC/OUTC/THER/DELETE), verifying:
   - Official 3-tier DELETE case accounting (unique DELETE IDs, matched DEMO IDs, removed DEMO rows)
   - Latest-(CASEVERSION, PRIMARYID) deduplication per CASEID across quarters
   - Whole-token drug matching separating single-agent oral agents from fixed-dose combinations
     (e.g., spironolactone/hydrochlorothiazide, ALDACTAZIDE) and compounded topical dermatology
     mixtures (e.g., spironolactone/tretinoin/minoxidil), while explicitly preserving oral tablets
     even when FDA FAERS 2026 ASCII exports miscode ICH oral route as 'Topical'
   - 5-category ISO 3166-1 alpha-2 country classification preserving 'NA' (Namibia) as Known_NonUS,
     separating supranational 'EU' (EMA/EudraVigilance), and flagging unassigned codes (ZZ/XK/XE/XG/XW)
   - Strict Primary-Suspect (ROLE_COD == 'PS') DRUG_SEQ linkage for BOTH INDI and THER (0 FDA_DT
     fallback; never labeling therapy duration as 'onset')
   - OpenFDA HTTP/JSON error handling (NOT_FOUND -> 0 vs RuntimeError on API/schema errors)
2. Section-scoped 2026 DailyMed SPL XML & Drugs@FDA verification across five oral agents:
   - BAXFENDY (baxdrostat, selective CYP11B2 ASI; NDA219878; FDA ORIG-1 approved May 15, 2026; SPL b1fc1ee7-facc-4099-b3db-a4c1daeaa4be v4 Sep 18, 2026)
   - KERENDIA (finerenone, non-steroidal MRA; NDA215341; ORIG-1 Jul 9, 2021 [T2DM CKD], SUPPL-9 Jul 11, 2025 [HF LVEF>=40%], SUPPL-11 Sep 16, 2026 [T1DM CKD / FINE-ONE]; SPL fc726765-5d5a-4d6e-b037-b847bda9fb7c v15 Sep 29, 2026)
   - ALDACTONE (spironolactone, steroidal MRA; NDA012151; ORIG-1 Jan 21, 1960; SPL 0fed2822-3a03-4b64-9857-c682fcd462bc, Nov 23, 2026)
   - INSPRA (eplerenone, selective steroidal MRA; NDA021437; ORIG-1 Sep 27, 2002; SPL 1a52bedc-8e2c-4116-a296-a87770676b4a, Feb 06, 2026)
   - ISTURISA (osilodrostat, dual CYP11B1/CYP11B2 positive control; NDA212801; ORIG-1 Mar 6, 2020; SPL f3a5ec24-63c3-4d83-b1c0-6c550fbe7ae2, Nov 19, 2025)
3. Official 5-quarter FDA FAERS Quarterly ASCII (2025Q3-2026Q3; auto-downloads from
   https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip when absent):
   - Five mutually exclusive Primary-Suspect contrasts across 16 explicit (Pure PT) & [Composite]
     endpoints and 6 confounding strata (Global_PS, HCP_Only, Cardiorenal_HTN_CKD_HF strictly PS
     DRUG_SEQ-linked, No_Concomitant_SGLT2i, US_REPORTER, Known_NonUS_REPORTER)
   - Tightly converged binomial IRLS GLM (statsmodels.GLM, tol=1e-10, pre-fit 2x2 zero-cell +
     multivariate nuisance-covariate separation pruning, never pruning primary exposure,
     max |grad| < 1e-6, max |beta| < 15.0, max SE < 10.0, post-outcome hospitalization excluded,
     per-stratum BH FDR adj_q_bh)
   - Within-arm co-reporting & negative-control calibration (SGLT2i, RAASi, Loop Diuretics vs.
     Levothyroxine, Pantoprazole, Atorvastatin)
   - Strictly PS DRUG_SEQ-linked THER duration forensics (start-to-stop and start-to-INIT_FDA_DT).

Tracked CSV outputs:
- fda_aldosterone_label_comparison.csv
- faers_aldosterone_cohort_audit.csv
- faers_aldosterone_results.csv
- faers_aldosterone_combo_benchmark.csv
- faers_aldosterone_multivariable_audit.csv
- faers_aldosterone_durations.csv
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
FAERS_DIR = CACHE_DIR / "faers_ascii"
DM_DIR = CACHE_DIR / "dailymed"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
DM_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = ["2025q3", "2025q4", "2026q1", "2026q2", "2026q3"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AldosteroneCardiorenalFAERS/1.0 (academic)"})

DAILYMED_SPLS: list[dict[str, str]] = [
    {
        "brand": "BAXFENDY", "generic": "Baxdrostat", "nda": "NDA219878",
        "setid": "b1fc1ee7-facc-4099-b3db-a4c1daeaa4be",
        "drug_class": "Oral Selective Aldosterone Synthase (CYP11B2) Inhibitor",
    },
    {
        "brand": "KERENDIA", "generic": "Finerenone", "nda": "NDA215341",
        "setid": "fc726765-5d5a-4d6e-b037-b847bda9fb7c",
        "drug_class": "Oral Non-Steroidal Mineralocorticoid Receptor (NR3C2) Antagonist",
    },
    {
        "brand": "ALDACTONE", "generic": "Spironolactone", "nda": "NDA012151",
        "setid": "0fed2822-3a03-4b64-9857-c682fcd462bc",
        "drug_class": "Oral Steroidal Mineralocorticoid Receptor Antagonist (Non-Selective)",
    },
    {
        "brand": "INSPRA", "generic": "Eplerenone", "nda": "NDA021437",
        "setid": "1a52bedc-8e2c-4116-a296-a87770676b4a",
        "drug_class": "Oral Selective Steroidal Mineralocorticoid Receptor Antagonist",
    },
    {
        "brand": "ISTURISA", "generic": "Osilodrostat", "nda": "NDA212801",
        "setid": "f3a5ec24-63c3-4d83-b1c0-6c550fbe7ae2",
        "drug_class": "Oral Dual CYP11B1/CYP11B2 Inhibitor (Cortisol-Suppression Positive Control)",
    },
]

# Whole-token ingredient/brand sets
DRUG_TOKENS: dict[str, frozenset[str]] = {
    "BAXDROSTAT": frozenset({"BAXDROSTAT", "BAXFENDY", "CIN107", "RO6836191"}),
    "FINERENONE": frozenset({"FINERENONE", "KERENDIA", "BAY948862"}),
    "SPIRONOLACTONE": frozenset({"SPIRONOLACTONE", "ALDACTONE", "CAROSPIR"}),
    "SPIRONOLACTONE_FDC_BRAND": frozenset({"ALDACTAZIDE", "LACTAZIDE", "LASILACTONE"}),
    "EPLERENONE": frozenset({"EPLERENONE", "INSPRA"}),
    "OSILODROSTAT": frozenset({"OSILODROSTAT", "ISTURISA", "LCI699"}),
    "COMED_SGLT2I": frozenset({
        "EMPAGLIFLOZIN", "JARDIANCE", "DAPAGLIFLOZIN", "FARXIGA", "FORXIGA",
        "CANAGLIFLOZIN", "INVOKANA", "ERTUGLIFLOZIN", "STEGLATRO", "SOTAGLIFLOZIN", "INPEFA",
    }),
    "COMED_RAASI": frozenset({
        "LISINOPRIL", "ENALAPRIL", "RAMIPRIL", "BENAZEPRIL", "PERINDOPRIL", "CAPTOPRIL", "QUINAPRIL",
        "LOSARTAN", "VALSARTAN", "IRBESARTAN", "CANDESARTAN", "OLMESARTAN", "TELMISARTAN", "AZILSARTAN",
        "SACUBITRIL", "ENTRESTO",
    }),
    "COMED_LOOP": frozenset({"FUROSEMIDE", "LASIX", "TORSEMIDE", "TORASEMIDE", "BUMETANIDE", "BUMEX"}),
    "NEGCTRL_LEVOTHYROXINE": frozenset({"LEVOTHYROXINE", "SYNTHROID", "EUTHYROX", "LEVOXYL"}),
    "NEGCTRL_PANTOPRAZOLE": frozenset({"PANTOPRAZOLE", "PROTONIX"}),
    "NEGCTRL_ATORVASTATIN": frozenset({"ATORVASTATIN", "LIPITOR"}),
}

CIN_CODE_RE = re.compile(r"\bCIN[-\s]?107\b")
BAY_CODE_RE = re.compile(r"\bBAY[-\s]?94[-\s]?8862\b")
LCI_CODE_RE = re.compile(r"\bLCI[-\s]?699\b")
TOKEN_RE = re.compile(r"[A-Z0-9]+")
TOPICAL_FORM_RE = re.compile(r"\b(?:CREAM|FOAM|OINTMENT|LOTION|SHAMPOO|CUTANEOUS|GEL|SOLUTION)\b")
SPIRO_DERM_COMBO_TOKS = frozenset({"TRETINOIN", "MINOXIDIL", "FINASTERIDE", "KETOCONAZOLE", "NIACINAMIDE", "AZELAIC", "CLINDAMYCIN"})
SPIRO_DIURETIC_COMBO_TOKS = frozenset({"HYDROCHLOROTHIAZIDE", "FUROSEMIDE", "ALTIZIDE", "BUTIZIDE", "TORASEMIDE", "TORSEMIDE"})

# Official 249 ISO 3166-1 alpha-2 codes (explicitly preserving 'NA' = Namibia; separating 'EU'; flagging ZZ/XK/XE/XG/XW)
ISO3166_ALPHA2: frozenset[str] = frozenset({
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT", "AU", "AW", "AX", "AZ",
    "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI", "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS",
    "BT", "BV", "BW", "BY", "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN",
    "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM", "DO", "DZ", "EC", "EE",
    "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK", "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF",
    "GG", "GH", "GI", "GL", "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM",
    "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ", "IR", "IS", "IT", "JE", "JM",
    "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN", "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC",
    "LI", "LK", "LR", "LS", "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK",
    "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW", "MX", "MY", "MZ", "NA",
    "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP", "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG",
    "PH", "PK", "PL", "PM", "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW",
    "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM", "SN", "SO", "SR", "SS",
    "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF", "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO",
    "TR", "TT", "TV", "TW", "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI",
    "VN", "VU", "WF", "WS", "YE", "YT", "ZA", "ZM", "ZW",
})
HCP_OCCP_CODES: frozenset[str] = frozenset({"MD", "PH", "HP"})

# Strict PS DRUG_SEQ-linked Indication Dictionaries (MedDRA Uppercase)
CARDIORENAL_INDI_PTS: frozenset[str] = frozenset({
    "HYPERTENSION", "ESSENTIAL HYPERTENSION", "RESISTANT HYPERTENSION", "BLOOD PRESSURE INCREASED",
    "CHRONIC KIDNEY DISEASE", "DIABETIC NEPHROPATHY", "DIABETIC KIDNEY DISEASE", "NEPHROPATHY",
    "ALBUMINURIA", "MICROALBUMINURIA", "PROTEINURIA", "RENAL IMPAIRMENT", "RENAL FAILURE",
    "HEART FAILURE", "CARDIAC FAILURE", "CARDIAC FAILURE CONGESTIVE", "CARDIAC FAILURE CHRONIC",
    "HEART FAILURE WITH PRESERVED EJECTION FRACTION", "HEART FAILURE WITH REDUCED EJECTION FRACTION",
    "LEFT VENTRICULAR FAILURE", "LEFT VENTRICULAR DYSFUNCTION", "CARDIOMYOPATHY", "CONGESTIVE CARDIOMYOPATHY",
    "MYOCARDIAL INFARCTION", "PRIMARY HYPERALDOSTERONISM", "HYPERALDOSTERONISM", "CONN'S SYNDROME",
    "FLUID RETENTION", "OEDEMA", "OEDEMA PERIPHERAL", "FLUID OVERLOAD", "HYPERVOLAEMIA",
    "TYPE 2 DIABETES MELLITUS", "DIABETES MELLITUS",
})
DERM_ENDOCRINE_NONCR_PTS: frozenset[str] = frozenset({
    "ACNE", "ACNE CYSTIC", "ALOPECIA", "ALOPECIA ANDROGENETIC", "FEMALE PATTERN BALDNESS",
    "HIRSUTISM", "POLYCYSTIC OVARIES", "HYPERANDROGENISM", "GENDER DYSPHORIA", "HORMONE THERAPY",
    "FEMINISING HORMONE THERAPY", "SEBORRHOEA",
})
CUSHINGS_PTS: frozenset[str] = frozenset({
    "CUSHING'S SYNDROME", "CUSHING'S DISEASE", "HYPERCORTISOLISM", "PITUITARY TUMOUR",
    "ADRENAL NEOPLASM", "ADRENAL ADENOMA", "ECTOPIC ACTH SYNDROME", "HYPERADRENOCORTICISM",
})
ASCITES_CIRRHOSIS_PTS: frozenset[str] = frozenset({
    "ASCITES", "HEPATIC CIRRHOSIS", "CIRRHOSIS ALCOHOLIC", "PORTAL HYPERTENSION", "LIVER DISORDER",
})

# 16 Explicit (Pure PT) & [Composite] Cardiorenal / Endocrine Safety Endpoints
ENDPOINTS: list[tuple[str, str, frozenset[str]]] = [
    ("Hyperkalaemia (Pure PT)", "Pure_PT", frozenset({"HYPERKALAEMIA"})),
    ("Hyponatraemia (Pure PT)", "Pure_PT", frozenset({"HYPONATRAEMIA"})),
    ("Hypotension / Syncope [Composite]", "Composite", frozenset({
        "HYPOTENSION", "ORTHOSTATIC HYPOTENSION", "BLOOD PRESSURE DECREASED", "SYNCOPE", "PRESYNCOPE",
    })),
    ("Acute Kidney Injury / eGFR Decreased [Composite]", "Composite", frozenset({
        "ACUTE KIDNEY INJURY", "RENAL IMPAIRMENT", "RENAL FAILURE",
        "GLOMERULAR FILTRATION RATE DECREASED", "BLOOD CREATININE INCREASED",
        "CHRONIC KIDNEY DISEASE", "AZOTAEMIA", "OLIGURIA", "ANURIA",
    })),
    ("Adrenal Insufficiency / Cortisol Decreased [Composite]", "Composite", frozenset({
        "ADRENAL INSUFFICIENCY", "ACUTE ADRENOCORTICAL INSUFFICIENCY", "ADRENAL CRISIS",
        "HYPOCORTISOLISM", "GLUCOCORTICOID DEFICIENCY", "BLOOD CORTISOL DECREASED",
        "CORTISOL DECREASED", "CORTISOL FREE URINE DECREASED", "SECONDARY ADRENOCORTICAL INSUFFICIENCY",
        "ADRENOCORTICAL INSUFFICIENCY ACUTE",
    })),
    ("Adrenal Insufficiency (Pure PT)", "Pure_PT", frozenset({"ADRENAL INSUFFICIENCY"})),
    ("Gynaecomastia / Anti-Androgenic [Composite]", "Composite", frozenset({
        "GYNAECOMASTIA", "BREAST ENLARGEMENT", "BREAST TENDERNESS", "NIPPLE PAIN",
        "ERECTILE DYSFUNCTION", "LIBIDO DECREASED", "BLOOD TESTOSTERONE DECREASED",
    })),
    ("Breast Pain / Menstrual / Endocrine [Composite]", "Composite", frozenset({
        "BREAST PAIN", "BREAST SWELLING", "MENORRHAGIA", "METRORRHAGIA", "AMENORRHOEA",
        "MENSTRUATION IRREGULAR", "OLIGOMENORRHOEA", "DYSMENORRHOEA",
        "POSTMENOPAUSAL HAEMORRHAGE", "VAGINAL HAEMORRHAGE", "HEAVY MENSTRUAL BLEEDING",
    })),
    ("Dizziness (Pure PT)", "Pure_PT", frozenset({"DIZZINESS"})),
    ("Fatigue / Asthenia [Composite]", "Composite", frozenset({
        "FATIGUE", "ASTHENIA", "MALAISE", "LETHARGY",
    })),
    ("Oedema Peripheral (Pure PT)", "Pure_PT", frozenset({"OEDEMA PERIPHERAL"})),
    ("Nausea (Pure PT)", "Pure_PT", frozenset({"NAUSEA"})),
    ("Diarrhoea (Pure PT)", "Pure_PT", frozenset({"DIARRHOEA"})),
    ("Hypokalaemia (Pure PT)", "Pure_PT", frozenset({"HYPOKALAEMIA"})),
    ("Hyperglycaemia / Diabetes [Composite]", "Composite", frozenset({
        "HYPERGLYCAEMIA", "BLOOD GLUCOSE INCREASED", "DIABETES MELLITUS",
        "DIABETES MELLITUS INADEQUATE CONTROL", "GLYCOSYLATED HAEMOGLOBIN INCREASED",
    })),
    ("Fatal Outcome (OUTC=DE)", "Outcome_Flag", frozenset({"__OUTC_DE__"})),
]


# ---------------------------------------------------------------------------
# Strict OpenFDA JSON Error-Handling Helper
# ---------------------------------------------------------------------------
def parse_openfda_count_response(status_code: int, payload: dict[str, Any], url: str) -> int:
    """Distinguish true OpenFDA zero-match NOT_FOUND from real API/endpoint failures."""
    if status_code == 200:
        total = payload.get("meta", {}).get("results", {}).get("total")
        if total is None:
            raise RuntimeError(f"Malformed OpenFDA 200 payload missing meta.results.total for {url}")
        return int(total)
    err = payload.get("error") or {}
    code = str(err.get("code", "")).upper()
    msg = str(err.get("message", ""))
    if status_code == 404 and code == "NOT_FOUND" and "no matches found" in msg.lower():
        return 0
    raise RuntimeError(f"OpenFDA error HTTP {status_code} ({code}: {msg}) for {url}")


# ---------------------------------------------------------------------------
# Normalization & Classification Helpers
# ---------------------------------------------------------------------------
def classify_country(raw_val: str) -> str:
    """5-category ISO 3166-1 alpha-2 validated country audit preserving 'NA' (Namibia) as Known_NonUS,
    separating supranational 'EU', and flagging unassigned/user-assigned codes (ZZ/XK/XE/XG/XW).
    """
    val = (raw_val or "").strip().upper()
    if not val or val in {"COUNTRY NOT SPECIFIED", "UNK", "UNKNOWN", "NS", "NONE"}:
        return "Unknown_Missing"
    if val == "US":
        return "US"
    if val == "EU":
        return "Supranational_EU"
    if val in ISO3166_ALPHA2:
        return "Known_NonUS"
    return "Unassigned_or_Invalid"


def match_drug_class(drugname: str, prod_ai: str, route: str = "", dose_form: str = "") -> set[str]:
    """Strict whole-token matcher isolating single-agent systemic therapies from FDCs & compounded topicals.
    NOTE: Explicitly ignores FDA FAERS 2026 'route == Topical' miscoding of oral tablets (e.g. BAXFENDY 1 mg QD,
    SPIRONOLACTONE 50 mg tablet), relying strictly on formulation/product tokens (CREAM/FOAM/TRETINOIN/MINOXIDIL).
    """
    dn_up = (drugname or "").upper()
    pa_up = (prod_ai or "").upper()
    df_up = (dose_form or "").upper()
    txt = f"{dn_up} {pa_up}"
    toks = set(TOKEN_RE.findall(txt))
    matched: set[str] = set()

    if (toks & DRUG_TOKENS["BAXDROSTAT"]) or CIN_CODE_RE.search(txt):
        matched.add("BAXDROSTAT")
    if (toks & DRUG_TOKENS["FINERENONE"]) or BAY_CODE_RE.search(txt):
        matched.add("FINERENONE")
    if (toks & DRUG_TOKENS["EPLERENONE"]):
        matched.add("EPLERENONE")
    if (toks & DRUG_TOKENS["OSILODROSTAT"]) or LCI_CODE_RE.search(txt):
        matched.add("OSILODROSTAT")

    if (toks & DRUG_TOKENS["SPIRONOLACTONE"]) or (toks & DRUG_TOKENS["SPIRONOLACTONE_FDC_BRAND"]):
        form_txt = f"{dn_up} {df_up}"
        if (toks & SPIRO_DERM_COMBO_TOKS) or bool(TOPICAL_FORM_RE.search(form_txt)):
            matched.add("SPIRONOLACTONE_TOPICAL_COMPOUND")
        elif (toks & DRUG_TOKENS["SPIRONOLACTONE_FDC_BRAND"]) or (toks & SPIRO_DIURETIC_COMBO_TOKS) or ("\\" in pa_up and "SPIRONOLACTONE" in pa_up):
            matched.add("SPIRONOLACTONE_FDC")
        else:
            matched.add("SPIRONOLACTONE")

    for cm in ("COMED_SGLT2I", "COMED_RAASI", "COMED_LOOP", "NEGCTRL_LEVOTHYROXINE", "NEGCTRL_PANTOPRAZOLE", "NEGCTRL_ATORVASTATIN"):
        if toks & DRUG_TOKENS[cm]:
            matched.add(cm)
    return matched


def classify_indication(pt_raw: str) -> str | None:
    pt = (pt_raw or "").strip().upper()
    if pt in CARDIORENAL_INDI_PTS:
        return "CARDIORENAL"
    if pt in DERM_ENDOCRINE_NONCR_PTS:
        return "DERM_NONCR"
    if pt in CUSHINGS_PTS:
        return "CUSHINGS"
    if pt in ASCITES_CIRRHOSIS_PTS:
        return "ASCITES_LIVER"
    return None


def parse_age_years(val_str: str, cod_str: str) -> float | None:
    s = (val_str or "").strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v < 0:
        return None
    c = (cod_str or "").strip().upper()
    if c == "YR":
        yr = v
    elif c == "DEC":
        yr = v * 10.0
    elif c == "MON":
        yr = v / 12.0
    elif c == "WK":
        yr = v / 52.1775
    elif c == "DY":
        yr = v / 365.25
    elif c == "HR":
        yr = v / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def parse_faers_date(raw: str) -> dt.date | None:
    s = (raw or "").strip()
    if len(s) == 8 and s.isdigit():
        try:
            d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
            if dt.date(1990, 1, 1) <= d <= dt.date(2027, 1, 1):
                return d
        except ValueError:
            return None
    return None


def _parse_drugsfda_html_dates(html_txt: str) -> tuple[str, str, str]:
    """Parse official FDA Drugs@FDA approval action dates (MM/DD/YYYY -> YYYY-MM-DD) from overview HTML."""
    hits = re.findall(
        r"(\d{2}/\d{2}/\d{4})\s*</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>",
        html_txt,
        re.I | re.S,
    )
    orig_dates: list[str] = []
    suppl_dates: list[str] = []
    eff_notes: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for dt_s, c2, c3 in hits:
        sub_lbl = " ".join(re.sub(r"<[^>]+>", " ", c2).split())
        cls_lbl = " ".join(re.sub(r"<[^>]+>", " ", c3).split())
        key = (dt_s, sub_lbl, cls_lbl)
        if key in seen:
            continue
        seen.add(key)
        try:
            iso = dt.datetime.strptime(dt_s, "%m/%d/%Y").strftime("%Y-%m-%d")
        except ValueError:
            continue
        up = sub_lbl.upper()
        if "ORIG" in up:
            orig_dates.append(iso)
        elif "SUPPL" in up:
            suppl_dates.append(iso)
            if "EFFICACY" in cls_lbl.upper() and iso >= "2024-01-01":
                eff_notes.append(f"{sub_lbl}:{iso} ({cls_lbl})")
    orig_dt = min(orig_dates) if orig_dates else ""
    latest_suppl = max(suppl_dates) if suppl_dates else ""
    return orig_dt, latest_suppl, "; ".join(sorted(set(eff_notes)))


def fetch_drugsfda_approval_dates(brand: str, nda: str) -> tuple[str, str, str, str]:
    """Fetch official FDA ORIG-1 and latest SUPPL approval dates via OpenFDA Drugs@FDA API with
    explicit error checking, falling back strictly to FDA's official Drugs@FDA web portal on HTTP 429.
    """
    dfda_json = DM_DIR / f"{brand}_{nda}.drugsfda.json"
    dfda_html = DM_DIR / f"{brand}_{nda}.drugsfda.html"

    # Try cached or live OpenFDA API first (never silently swallowing non-429 API errors)
    if dfda_json.exists():
        res = json.loads(dfda_json.read_text(encoding="utf-8")).get("results", [{}])[0]
        subs = sorted(res.get("submissions", []), key=lambda x: x.get("submission_status_date", ""))
        orig_subs = [s for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
        suppls = [s for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP"]
        def _fmt(s_dt: str) -> str:
            return f"{s_dt[:4]}-{s_dt[4:6]}-{s_dt[6:8]}" if len(s_dt) == 8 else s_dt
        orig_dt = _fmt(orig_subs[0].get("submission_status_date", "")) if orig_subs else ""
        latest_suppl = _fmt(suppls[-1].get("submission_status_date", "")) if suppls else ""
        if orig_dt:
            return orig_dt, latest_suppl, "", "OpenFDA_drugsfda_json"

    if not dfda_html.exists():
        rate_limited = False
        url = "https://api.fda.gov/drug/drugsfda.json"
        for attempt in range(3):
            r = SESSION.get(url, params={"search": f'application_number:"{nda}"', "limit": 1}, timeout=25)
            if r.status_code == 200:
                payload = r.json()
                _ = parse_openfda_count_response(r.status_code, payload, url)
                dfda_json.write_text(r.text, encoding="utf-8")
                res = payload.get("results", [{}])[0]
                subs = sorted(res.get("submissions", []), key=lambda x: x.get("submission_status_date", ""))
                orig_subs = [s for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
                suppls = [s for s in subs if s.get("submission_type") == "SUPPL" and s.get("submission_status") == "AP"]
                def _fmt2(s_dt: str) -> str:
                    return f"{s_dt[:4]}-{s_dt[4:6]}-{s_dt[6:8]}" if len(s_dt) == 8 else s_dt
                orig_dt = _fmt2(orig_subs[0].get("submission_status_date", "")) if orig_subs else ""
                latest_suppl = _fmt2(suppls[-1].get("submission_status_date", "")) if suppls else ""
                if orig_dt:
                    return orig_dt, latest_suppl, "", "OpenFDA_drugsfda_json"
                break
            if r.status_code == 429:
                rate_limited = True
                time.sleep(2.0 * (attempt + 1))
                continue
            # Explicitly invoke strict OpenFDA error handler on 404/5xx
            payload = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if parse_openfda_count_response(r.status_code, payload, url) == 0:
                break

        # Official FDA Drugs@FDA portal fallback on OpenFDA 429 rate-limit
        appl_no = re.sub(r"[^0-9]", "", nda)
        portal_url = f"https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm?event=overview.process&ApplNo={appl_no}"
        r_html = SESSION.get(
            portal_url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            timeout=30,
        )
        r_html.raise_for_status()
        dfda_html.write_text(r_html.text, encoding="utf-8")
        time.sleep(0.35)
        if rate_limited:
            print(f"  [INFO] OpenFDA 429 for {nda}; verified live via official FDA Drugs@FDA portal ({appl_no})")

    orig_dt, latest_suppl, eff_notes = _parse_drugsfda_html_dates(dfda_html.read_text(encoding="utf-8"))
    if not orig_dt:
        raise RuntimeError(f"Failed to resolve official FDA ORIG-1 approval date for {brand} ({nda})")
    return orig_dt, latest_suppl, eff_notes, "FDA_DrugsAtFDA_Portal"


# ---------------------------------------------------------------------------
# 1. Section-Scoped 2026 DailyMed SPL XML + Drugs@FDA Audit
# ---------------------------------------------------------------------------
def audit_dailymed_and_drugsfda() -> pd.DataFrame:
    ns = {"hl7": "urn:hl7-org:v3"}
    rows: list[dict[str, Any]] = []

    for item in DAILYMED_SPLS:
        brand = item["brand"]
        setid = item["setid"]
        nda = item["nda"]

        xml_p = DM_DIR / f"{brand}_{setid}.xml"
        meta_p = DM_DIR / f"{brand}_{setid}.meta.json"

        if not xml_p.exists() or xml_p.stat().st_size < 5000:
            r = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=60)
            r.raise_for_status()
            xml_p.write_bytes(r.content)
            time.sleep(0.25)
        if not meta_p.exists():
            r = SESSION.get("https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json", params={"setid": setid}, timeout=30)
            r.raise_for_status()
            meta_p.write_text(r.text, encoding="utf-8")
            time.sleep(0.2)

        orig_dt, latest_suppl_dt, recent_eff_suppls, dfda_src = fetch_drugsfda_approval_dates(brand, nda)

        dm_meta_rows = json.loads(meta_p.read_text(encoding="utf-8")).get("data", [])
        dm_meta = dm_meta_rows[0] if dm_meta_rows else {}

        xml_bytes = xml_p.read_bytes()
        root = ET.fromstring(xml_bytes)
        eff_el = root.find("hl7:effectiveTime", ns)
        eff_time = eff_el.attrib.get("value", "") if eff_el is not None else ""

        sec_map: dict[str, str] = {}
        sec5_subtitles: list[str] = []
        for sec in root.findall(".//hl7:section", ns):
            cel = sec.find("hl7:code", ns)
            code = cel.attrib.get("code", "") if cel is not None else ""
            if code:
                txt = " ".join("".join(sec.itertext()).split())
                sec_map[code] = (sec_map.get(code, "") + " " + txt).strip()
            if code == "43685-7":
                for st in sec.findall("./hl7:component/hl7:section/hl7:title", ns):
                    t_str = " ".join("".join(st.itertext()).split())
                    if t_str:
                        sec5_subtitles.append(t_str)

        box = sec_map.get("34066-1", "")
        sec1 = sec_map.get("34067-9", "")
        sec2 = sec_map.get("34068-7", "")
        sec4 = sec_map.get("34070-3", "")
        sec5 = sec_map.get("43685-7", "")
        sec6 = sec_map.get("34084-4", "")
        sec7 = sec_map.get("34073-7", "")
        sec8_1 = sec_map.get("42228-7", "")
        sec11 = sec_map.get("34089-3", "")
        sec12_3 = sec_map.get("43682-4", "")

        s4_low, s5_low, s6_low, s7_low, s12_low = sec4.lower(), sec5.lower(), sec6.lower(), sec7.lower(), sec12_3.lower()
        s5_sub_low = " | ".join(sec5_subtitles).lower()

        rows.append(
            {
                "brand": brand,
                "generic_name": item["generic"],
                "nda": nda,
                "drug_class": item["drug_class"],
                "drugsfda_orig_ap_date": orig_dt,
                "drugsfda_latest_suppl_date": latest_suppl_dt,
                "drugsfda_recent_efficacy_suppls": recent_eff_suppls,
                "drugsfda_source": dfda_src,
                "dailymed_setid": setid,
                "spl_version": dm_meta.get("spl_version", ""),
                "spl_effective_time": eff_time,
                "dailymed_published_date": dm_meta.get("published_date", ""),
                "full_xml_bytes": len(xml_bytes),
                "has_boxed_warning": len(box) > 30,
                "sec4_contraindications_none": bool(re.search(r"\bnone\b", s4_low)) and len(sec4) < 80,
                "sec4_strong_cyp3a_contraindicated": "cyp3a" in s4_low,
                "sec4_adrenal_insuff_contraindicated": ("adrenal insufficiency" in s4_low) or ("addison" in s4_low),
                "sec5_subsection_titles": " | ".join(sec5_subtitles),
                "sec5_hyperkalemia": "hyperkalemia" in s5_sub_low,
                "sec5_hyponatremia": ("hyponatremia" in s5_sub_low) or ("electrolyte" in s5_sub_low and "hyponatremia" in s5_low),
                "sec5_hypotension": "hypotension" in s5_sub_low,
                # Match worsening renal function strictly on Section 5 subsection headings (eliminates INSPRA false positive!)
                "sec5_worsening_renal": ("renal function" in s5_sub_low) or ("worsening renal" in s5_sub_low) or ("acute kidney" in s5_sub_low),
                "sec5_adrenal_insuff_hypocortisolism": ("hypocortisolism" in s5_sub_low) or ("adrenal insufficiency" in s5_sub_low),
                "sec5_embryo_fetal": ("embryo-fetal" in s5_sub_low) or ("fetal toxicity" in s5_sub_low),
                "sec5_gynecomastia": "gynecomastia" in s5_sub_low,
                "sec5_qt_prolongation": "qt" in s5_sub_low and "prolongation" in s5_sub_low,
                "sec6_gynecomastia_listed": "gynecomastia" in s6_low,
                "sec7_cyp3a_ddi": "cyp3a" in s7_low or "cyp3a" in s12_low,
                "sec12_3_pgp_or_bcrp": ("p-gp" in s12_low) or ("p-glycoprotein" in s12_low) or ("bcrp" in s12_low),
                "sec11_formula_match": (re.search(r"C\d+H\d+[A-Z0-9]*", sec11).group(0) if re.search(r"C\d+H\d+[A-Z0-9]*", sec11) else ""),
                "sec2_dosage_excerpt": sec2[:260],
                "sec8_1_pregnancy_note": sec8_1[:160],
                "sec1_excerpt": sec1[:880],
                "sec5_excerpt": sec5[:360],
            }
        )

    df = pd.DataFrame(rows)
    # Live regulatory verification assertions
    bax = df[df["brand"] == "BAXFENDY"].iloc[0]
    ker = df[df["brand"] == "KERENDIA"].iloc[0]
    ald = df[df["brand"] == "ALDACTONE"].iloc[0]
    ins = df[df["brand"] == "INSPRA"].iloc[0]
    ist = df[df["brand"] == "ISTURISA"].iloc[0]
    assert bax["drugsfda_orig_ap_date"] == "2026-05-15", f"Expected BAXFENDY ORIG-1 2026-05-15, got {bax['drugsfda_orig_ap_date']}"
    assert ker["drugsfda_orig_ap_date"] == "2021-07-09", f"Expected KERENDIA ORIG-1 2021-07-09, got {ker['drugsfda_orig_ap_date']}"
    assert bool(bax["sec4_contraindications_none"]), "Expected BAXFENDY Sec 4 Contraindications: None"
    assert bool(bax["sec5_hyperkalemia"]) and bool(bax["sec5_hyponatremia"]), "Expected BAXFENDY Sec 5 Hyperkalemia & Hyponatremia"
    assert not bool(bax["sec5_worsening_renal"]), "Expected BAXFENDY Sec 5 worsening renal = False"
    assert bool(ker["sec4_strong_cyp3a_contraindicated"]) and bool(ker["sec4_adrenal_insuff_contraindicated"]), "Expected KERENDIA Sec 4 CYP3A4 + adrenal insuff"
    assert bool(ker["sec5_worsening_renal"]), "Expected KERENDIA Sec 5.2 Worsening of Renal Function in HF = True"
    assert "Type 1 diabetes" in str(ker["sec1_excerpt"]) and "LVEF" in str(ker["sec1_excerpt"]), "Expected all 3 KERENDIA indications in Sec 1"
    assert bool(ald["sec5_gynecomastia"]) and bool(ald["sec5_worsening_renal"]), "Expected ALDACTONE Sec 5 Gynecomastia & Worsening Renal"
    assert not bool(ins["sec5_worsening_renal"]), "Expected INSPRA Sec 5 worsening renal = False (Sec 5 has only 5.1 Hyperkalemia)"
    assert bool(ist["sec5_adrenal_insuff_hypocortisolism"]), "Expected ISTURISA Sec 5 Hypocortisolism"
    out = BASE_DIR / "fda_aldosterone_label_comparison.csv"
    df.to_csv(out, index=False)
    print(f"[PASS] Pillar 2A: wrote {out.name} (5 live 2026 DailyMed SPL XMLs + official FDA Drugs@FDA dates verified)")
    return df


# ---------------------------------------------------------------------------
# 2. Official FAERS Quarterly ASCII Streaming Parser
# ---------------------------------------------------------------------------
def ensure_faers_zips(faers_dir: Path, quarters: list[str]) -> list[Path]:
    paths: list[Path] = []
    for q in quarters:
        zp = faers_dir / f"faers_ascii_{q}.zip"
        if not zp.exists() or zp.stat().st_size < 1_000_000:
            url = f"https://fis.fda.gov/content/Exports/faers_ascii_{q}.zip"
            print(f"Downloading {url} ...")
            with SESSION.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(zp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            time.sleep(0.5)
        paths.append(zp)
    return paths


def _find_member(zf: zipfile.ZipFile, prefix: str) -> str | None:
    p_up = prefix.upper()
    for n in zf.namelist():
        base = Path(n).name.upper()
        if base.startswith(p_up) and base.endswith(".TXT"):
            return n
    return None


def stream_faers_archives(zip_paths: list[Path]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    # Pass 1: DELETE files across all quarters
    deleted_caseids: set[str] = set()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            del_m = _find_member(zf, "DELETE")
            if del_m:
                with zf.open(del_m) as f:
                    for line in f:
                        s = line.decode("latin-1", errors="replace").strip()
                        if s and s[0].isdigit():
                            deleted_caseids.add(s)

    # Pass 2: DEMO files — 3-tier DELETE + latest-(CASEVERSION, PRIMARYID) dedup
    total_demo_rows = 0
    matched_deleted_caseids: set[str] = set()
    removed_demo_rows = 0
    best_by_caseid: dict[str, tuple[int, int, dict[str, Any]]] = {}

    for zp in zip_paths:
        q_lbl = zp.stem.replace("faers_ascii_", "").upper()
        with zipfile.ZipFile(zp) as zf:
            demo_m = _find_member(zf, "DEMO")
            assert demo_m is not None, f"Missing DEMO in {zp.name}"
            with zf.open(demo_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_cid, i_ver = col["primaryid"], col["caseid"], col["caseversion"]
                i_ev = col.get("event_dt", -1)
                i_init = col.get("init_fda_dt", -1)
                i_age, i_ac = col.get("age", -1), col.get("age_cod", -1)
                i_sex, i_occp = col.get("sex", -1), col.get("occp_cod", -1)
                i_occr, i_rep = col.get("occr_country", -1), col.get("reporter_country", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= max(i_pid, i_cid, i_ver):
                        continue
                    total_demo_rows += 1
                    cid = parts[i_cid].strip()
                    if cid in deleted_caseids:
                        matched_deleted_caseids.add(cid)
                        removed_demo_rows += 1
                        continue
                    pid_str = parts[i_pid].strip()
                    try:
                        pid_int = int(pid_str)
                        ver_int = int(parts[i_ver].strip())
                    except ValueError:
                        continue
                    prev = best_by_caseid.get(cid)
                    if prev is None or (ver_int, pid_int) > (prev[0], prev[1]):
                        occr_raw = parts[i_occr] if 0 <= i_occr < len(parts) else ""
                        rep_raw = parts[i_rep] if 0 <= i_rep < len(parts) else ""
                        rec = {
                            "primaryid": pid_str,
                            "caseid": cid,
                            "quarter": q_lbl,
                            "event_dt_raw": parts[i_ev].strip() if 0 <= i_ev < len(parts) else "",
                            "init_fda_dt_raw": parts[i_init].strip() if 0 <= i_init < len(parts) else "",
                            "init_fda_dt": parse_faers_date(parts[i_init] if 0 <= i_init < len(parts) else ""),
                            "age_yr": parse_age_years(
                                parts[i_age] if 0 <= i_age < len(parts) else "",
                                parts[i_ac] if 0 <= i_ac < len(parts) else "",
                            ),
                            "sex": (parts[i_sex].strip().upper() if 0 <= i_sex < len(parts) else ""),
                            "occp_cod": (parts[i_occp].strip().upper() if 0 <= i_occp < len(parts) else ""),
                            "occr_country_cat": classify_country(occr_raw),
                            "reporter_country_cat": classify_country(rep_raw),
                        }
                        best_by_caseid[cid] = (ver_int, pid_int, rec)

    kept_cases: dict[str, dict[str, Any]] = {v[2]["primaryid"]: v[2] for v in best_by_caseid.values()}
    unique_surviving_cases = len(kept_cases)

    # Pass 3: DRUG files — focal 5 arms + excluded FDC/topical audit + co-medications
    target_set = {
        "BAXDROSTAT", "FINERENONE", "SPIRONOLACTONE", "EPLERENONE", "OSILODROSTAT",
        "SPIRONOLACTONE_FDC", "SPIRONOLACTONE_TOPICAL_COMPOUND",
    }
    pid_ps_targets: dict[str, set[str]] = defaultdict(set)
    pid_any_targets: dict[str, set[str]] = defaultdict(set)
    pid_ps_target_seqs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_comed_tags: dict[str, set[str]] = defaultdict(set)
    route_topical_miscoded_ps: dict[str, int] = defaultdict(int)
    raw_ps_drug_rows: dict[str, int] = defaultdict(int)
    nonoral_route_ps: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            drug_m = _find_member(zf, "DRUG")
            assert drug_m is not None
            with zf.open(drug_m) as f:
                hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                col = {n: i for i, n in enumerate(hdr)}
                i_pid, i_seq, i_role, i_dn = col["primaryid"], col["drug_seq"], col["role_cod"], col["drugname"]
                i_pai = col.get("prod_ai", -1)
                i_rt = col.get("route", -1)
                i_df = col.get("dose_form", -1)
                for line in f:
                    parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                    if len(parts) <= i_dn:
                        continue
                    pid = parts[i_pid].strip()
                    if pid not in kept_cases:
                        continue
                    dn = parts[i_dn]
                    pai = parts[i_pai] if 0 <= i_pai < len(parts) else ""
                    rt = parts[i_rt] if 0 <= i_rt < len(parts) else ""
                    dfm = parts[i_df] if 0 <= i_df < len(parts) else ""
                    tags = match_drug_class(dn, pai, rt, dfm)
                    if not tags:
                        continue
                    role = parts[i_role].strip().upper()
                    dseq = parts[i_seq].strip()
                    for tg in tags:
                        if tg in target_set:
                            pid_any_targets[pid].add(tg)
                            if role == "PS":
                                pid_ps_targets[pid].add(tg)
                                pid_ps_target_seqs[pid][tg].add(dseq)
                                raw_ps_drug_rows[tg] += 1
                                rt_clean = rt.strip()
                                rt_up = rt_clean.upper()
                                if rt_up == "TOPICAL":
                                    route_topical_miscoded_ps[tg] += 1
                                elif rt_up and rt_up not in ("ORAL", "ORAL USE", "UNKNOWN"):
                                    nonoral_route_ps[tg][rt_clean] += 1
                        else:
                            pid_comed_tags[pid].add(tg)

    focal_pids = set(pid_any_targets.keys())

    # Pass 4: REAC, INDI, OUTC, THER strictly for focal_pids
    pid_reacs: dict[str, set[str]] = defaultdict(set)
    pid_outc: dict[str, set[str]] = defaultdict(set)
    pid_indi_by_seq: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    pid_indi_all: dict[str, set[str]] = defaultdict(set)
    pid_ther: dict[str, list[tuple[str, dt.date | None, dt.date | None]]] = defaultdict(list)

    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            reac_m = _find_member(zf, "REAC")
            if reac_m:
                with zf.open(reac_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_pt = col["primaryid"], col["pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_reacs[pid].add(parts[i_pt].strip().upper())

            indi_m = _find_member(zf, "INDI")
            if indi_m:
                with zf.open(indi_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq, i_pt = col["primaryid"], col["indi_drug_seq"], col["indi_pt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_pt:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                cls = classify_indication(parts[i_pt])
                                if cls:
                                    pid_indi_by_seq[pid][parts[i_seq].strip()].add(cls)
                                    pid_indi_all[pid].add(cls)

            outc_m = _find_member(zf, "OUTC")
            if outc_m:
                with zf.open(outc_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_oc = col["primaryid"], col["outc_cod"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > i_oc:
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_outc[pid].add(parts[i_oc].strip().upper())

            ther_m = _find_member(zf, "THER")
            if ther_m:
                with zf.open(ther_m) as f:
                    hdr = [h.strip().lower() for h in f.readline().decode("latin-1").rstrip("\r\n").split("$")]
                    col = {n: i for i, n in enumerate(hdr)}
                    i_pid, i_seq = col["primaryid"], col["dsg_drug_seq"]
                    i_st, i_en = col["start_dt"], col["end_dt"]
                    for line in f:
                        parts = line.decode("latin-1", errors="replace").rstrip("\r\n").split("$")
                        if len(parts) > max(i_st, i_en):
                            pid = parts[i_pid].strip()
                            if pid in focal_pids:
                                pid_ther[pid].append(
                                    (
                                        parts[i_seq].strip(),
                                        parse_faers_date(parts[i_st]),
                                        parse_faers_date(parts[i_en]),
                                    )
                                )

    cases: dict[str, dict[str, Any]] = {}
    for pid in focal_pids:
        rec = dict(kept_cases[pid])
        rec["ps_targets"] = pid_ps_targets.get(pid, set())
        rec["any_targets"] = pid_any_targets.get(pid, set())
        rec["ps_target_seqs"] = pid_ps_target_seqs.get(pid, {})
        rec["comeds"] = pid_comed_tags.get(pid, set())
        rec["reacs"] = pid_reacs.get(pid, set())
        rec["outc"] = pid_outc.get(pid, set())
        rec["indi_by_seq"] = pid_indi_by_seq.get(pid, {})
        rec["indi_all"] = pid_indi_all.get(pid, set())
        rec["ther"] = pid_ther.get(pid, [])
        cases[pid] = rec

    audit = {
        "quarters": ",".join(q.upper() for q in QUARTERS),
        "raw_demo_rows": total_demo_rows,
        "delete_file_unique_caseids": len(deleted_caseids),
        "deleted_caseids_matched_in_demo": len(matched_deleted_caseids),
        "deleted_demo_rows_removed": removed_demo_rows,
        "unique_surviving_cases": unique_surviving_cases,
        "focal_any_role_cases": len(cases),
        "raw_ps_drug_rows": dict(raw_ps_drug_rows),
        "route_topical_miscoded_ps": dict(route_topical_miscoded_ps),
        "nonoral_route_ps": {k: dict(v) for k, v in nonoral_route_ps.items()},
    }
    return cases, audit


# ---------------------------------------------------------------------------
# 3. Build Mutually Exclusive Primary-Suspect Analysis Frame & Duration Forensics
# ---------------------------------------------------------------------------
PRIMARY_ARMS = ("BAXDROSTAT", "FINERENONE", "SPIRONOLACTONE", "EPLERENONE", "OSILODROSTAT")


def build_ps_cohort_frame(cases: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, int]]:
    rows: list[dict[str, Any]] = []
    overlap_excluded = 0
    fdc_or_topical_excluded = 0
    for pid, rec in cases.items():
        ps_t = rec["ps_targets"]
        # Exclude FDC and compounded topical spironolactone from clean single-agent arms
        if not (ps_t & set(PRIMARY_ARMS)):
            if ps_t & {"SPIRONOLACTONE_FDC", "SPIRONOLACTONE_TOPICAL_COMPOUND"}:
                fdc_or_topical_excluded += 1
            continue
        arms_hit = sorted(ps_t & set(PRIMARY_ARMS))
        if len(arms_hit) > 1:
            overlap_excluded += 1
            continue
        arm = arms_hit[0]
        ps_seqs = rec["ps_target_seqs"].get(arm, set())

        # Strict PS DRUG_SEQ-linked indication classes!
        seq_indis: set[str] = set()
        for sq in ps_seqs:
            seq_indis |= rec["indi_by_seq"].get(sq, set())

        row: dict[str, Any] = {
            "primaryid": pid,
            "caseid": rec["caseid"],
            "quarter": rec["quarter"],
            "drug_arm": arm,
            "age_yr": rec["age_yr"] if rec["age_yr"] is not None else np.nan,
            "age_ge60": int(rec["age_yr"] is not None and rec["age_yr"] >= 60.0),
            "age_missing": int(rec["age_yr"] is None),
            "sex_male": int(rec["sex"] == "M"),
            "sex_female": int(rec["sex"] == "F"),
            "hcp_reporter": int(rec["occp_cod"] in HCP_OCCP_CODES),
            "us_reporter": int(rec["reporter_country_cat"] == "US"),
            "known_nonus_reporter": int(rec["reporter_country_cat"] in {"Known_NonUS", "Supranational_EU"}),
            "occr_country_cat": rec["occr_country_cat"],
            "reporter_country_cat": rec["reporter_country_cat"],
            "indi_seq_cardiorenal": int("CARDIORENAL" in seq_indis),
            "indi_seq_derm_noncr": int("DERM_NONCR" in seq_indis),
            "indi_seq_cushings": int("CUSHINGS" in seq_indis),
            "indi_seq_ascites_liver": int("ASCITES_LIVER" in seq_indis),
            "has_sglt2i": int("COMED_SGLT2I" in rec["comeds"]),
            "has_raasi": int("COMED_RAASI" in rec["comeds"]),
            "has_loop": int("COMED_LOOP" in rec["comeds"]),
            "has_neg_levo": int("NEGCTRL_LEVOTHYROXINE" in rec["comeds"]),
            "has_neg_panto": int("NEGCTRL_PANTOPRAZOLE" in rec["comeds"]),
            "has_neg_atorva": int("NEGCTRL_ATORVASTATIN" in rec["comeds"]),
            "outc_ho": int("HO" in rec["outc"]),
            "outc_de": int("DE" in rec["outc"]),
        }
        reacs = rec["reacs"]
        for ep_name, ep_kind, pts in ENDPOINTS:
            col_key = f"ep__{ep_name}"
            if ep_kind == "Outcome_Flag":
                row[col_key] = int("DE" in rec["outc"])
            else:
                row[col_key] = int(bool(reacs & pts))
        rows.append(row)

    return pd.DataFrame(rows), {
        "dual_ps_overlap_excluded": overlap_excluded,
        "spiro_fdc_or_topical_excluded": fdc_or_topical_excluded,
    }


def compute_ther_durations(cases: dict[str, dict[str, Any]], ps_df: pd.DataFrame, save_csv: bool = True) -> pd.DataFrame:
    """Strictly PS DRUG_SEQ-linked THER duration forensics (0 FDA_DT fallback; never labeled 'onset')."""
    rows = []
    for arm in PRIMARY_ARMS:
        sub_all = ps_df[ps_df["drug_arm"] == arm]
        sub_cr = sub_all[sub_all["indi_seq_cardiorenal"] == 1]
        for strat_lbl, sdf in [("All_PS_Pooled", sub_all), ("Cardiorenal_PS_SeqLinked", sub_cr)]:
            stop_days: list[int] = []
            init_days: list[int] = []
            for pid in sdf["primaryid"].tolist():
                rec = cases[pid]
                ps_seqs = rec["ps_target_seqs"].get(arm, set())
                init_dt = rec["init_fda_dt"]
                c_stop: list[int] = []
                c_init: list[int] = []
                for dseq, st_dt, en_dt in rec["ther"]:
                    if dseq not in ps_seqs or st_dt is None:
                        continue
                    if en_dt is not None and 0 <= (en_dt - st_dt).days <= 3650:
                        c_stop.append((en_dt - st_dt).days)
                    if init_dt is not None and 0 <= (init_dt - st_dt).days <= 3650:
                        c_init.append((init_dt - st_dt).days)
                if c_stop:
                    stop_days.append(max(c_stop))
                if c_init:
                    init_days.append(max(c_init))

            def _summ(arr: list[int]) -> tuple[int, float, float, float]:
                if not arr:
                    return 0, np.nan, np.nan, np.nan
                a = np.array(arr, dtype=float)
                return len(arr), round(float(np.median(a)), 1), round(float(np.quantile(a, 0.25)), 1), round(float(np.quantile(a, 0.75)), 1)

            ns, ms, q25s, q75s = _summ(stop_days)
            ni, mi, q25i, q75i = _summ(init_days)
            rows.append(
                {
                    "drug_arm": arm,
                    "stratum": strat_lbl,
                    "n_cases_in_stratum": len(sdf),
                    "n_with_ps_start_to_stop": ns,
                    "start_to_stop_median_days": ms,
                    "start_to_stop_iqr_lo": q25s,
                    "start_to_stop_iqr_hi": q75s,
                    "n_with_ps_start_to_init_fda_dt": ni,
                    "start_to_init_fda_dt_median_days": mi,
                    "start_to_init_fda_dt_iqr_lo": q25i,
                    "start_to_init_fda_dt_iqr_hi": q75i,
                    "fda_dt_fallback_used": False,
                    "duration_epistemology_note": "Strictly PS DRUG_SEQ-linked therapy duration (start-to-stop or start-to-INIT_FDA_DT); NOT adverse-event onset latency",
                }
            )
    df = pd.DataFrame(rows)
    if save_csv:
        df.to_csv(BASE_DIR / "faers_aldosterone_durations.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# 4. Embedded Production Unit Tests
# ---------------------------------------------------------------------------
def run_unit_tests() -> None:
    # A. OpenFDA HTTP/JSON error handling
    assert parse_openfda_count_response(200, {"meta": {"results": {"total": 274}}}, "u") == 274
    assert parse_openfda_count_response(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}}, "u") == 0
    for sc, pl in [
        (404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Invalid endpoint"}}),
        (200, {"meta": {}}),
        (500, {"error": {"code": "SERVER_ERROR", "message": "Boom"}}),
    ]:
        try:
            parse_openfda_count_response(sc, pl, "u")
            raise AssertionError("Expected RuntimeError on invalid OpenFDA response")
        except RuntimeError:
            pass

    # B. Whole-token matching + FDC/topical isolation + oral-route-miscoded-as-Topical preservation
    assert "BAXDROSTAT" in match_drug_class("BAXFENDY", "BAXDROSTAT", "Topical", "")
    assert "FINERENONE" in match_drug_class("KERENDIA 10 MG", "FINERENONE", "Topical", "TABLET")
    assert "SPIRONOLACTONE" in match_drug_class("ALDACTONE", "SPIRONOLACTONE", "Topical", "TABLET")
    assert "SPIRONOLACTONE_FDC" in match_drug_class("ALDACTAZIDE", "HYDROCHLOROTHIAZIDE\\SPIRONOLACTONE", "ORAL", "TABLET")
    assert "SPIRONOLACTONE" not in match_drug_class("HYDROCHLOROTHIAZIDE\\SPIRONOLACTONE", "HYDROCHLOROTHIAZIDE\\SPIRONOLACTONE")
    assert "SPIRONOLACTONE_TOPICAL_COMPOUND" in match_drug_class("SPIRONOLACTONE\\TRETINOIN", "SPIRONOLACTONE\\TRETINOIN")
    assert "SPIRONOLACTONE_TOPICAL_COMPOUND" in match_drug_class("SPIRONOLACTONE 5% CREAM", "SPIRONOLACTONE", "TOPICAL", "CREAM")
    assert "SPIRONOLACTONE_TOPICAL_COMPOUND" in match_drug_class("SPIRONOLACTONE 5% GEL", "SPIRONOLACTONE", "TOPICAL", "GEL")
    assert "SPIRONOLACTONE_TOPICAL_COMPOUND" in match_drug_class("SPIRONOLACTONE TOPICAL SOLUTION", "SPIRONOLACTONE", "TOPICAL", "SOLUTION")
    assert "SPIRONOLACTONE" in match_drug_class("ALDACTONE", "SPIRONOLACTONE", "ORAL", "GELATIN CAPSULE")
    assert "SPIRONOLACTONE_TOPICAL_COMPOUND" not in match_drug_class("ALDACTONE", "SPIRONOLACTONE", "ORAL", "GELATIN CAPSULE")
    assert "SPIRONOLACTONE" not in match_drug_class("WINLEVI", "CLASCOTERONE", "TOPICAL", "CREAM")
    assert "EPLERENONE" in match_drug_class("INSPRA", "EPLERENONE")
    assert "OSILODROSTAT" in match_drug_class("ISTURISA", "OSILODROSTAT PHOSPHATE")

    # C. 5-category ISO country classification preserving 'NA' (Namibia)
    assert classify_country("US") == "US"
    assert classify_country("NA") == "Known_NonUS"
    assert classify_country("EU") == "Supranational_EU"
    assert classify_country("COUNTRY NOT SPECIFIED") == "Unknown_Missing"
    for bad in ("ZZ", "XK", "XE", "XG", "XW"):
        assert classify_country(bad) == "Unassigned_or_Invalid"

    # D. End-to-end synthetic 2-quarter FAERS ZIP test
    with tempfile.TemporaryDirectory() as td:
        z1 = Path(td) / "faers_ascii_2025q3.zip"
        z2 = Path(td) / "faers_ascii_2025q4.zip"
        with zipfile.ZipFile(z1, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q3.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$occr_country$reporter_country\n"
                "1001$100$1$20251015$20251020$20251022$68$YR$M$MD$US$US\n"
                "2001$200$1$20251016$20251025$20251026$64$YR$F$PH$NA$NA\n"
                "3001$300$1$20251017$20251028$20251029$72$YR$M$CN$US$US\n"
                "4001$400$1$20251018$20251030$20251031$65$YR$F$MD$EU$EU\n"
                "5001$500$1$20251019$20251101$20251102$28$YR$F$MD$US$US\n",
            )
            zf.writestr(
                "ASCII/DRUG25Q3.txt",
                "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n"
                "1001$100$1$PS$BAXFENDY$BAXDROSTAT$Topical$TABLET\n"
                "2001$200$1$PS$KERENDIA$FINERENONE$Topical$TABLET\n"
                "3001$300$1$PS$ALDACTONE$SPIRONOLACTONE$ORAL$TABLET\n"
                "4001$400$1$PS$BAXFENDY$BAXDROSTAT$Topical$\n"
                "4001$400$2$SS$BAXFENDY$BAXDROSTAT$Topical$\n"
                "5001$500$1$PS$SPIRONOLACTONE\\TRETINOIN$SPIRONOLACTONE\\TRETINOIN$TOPICAL$CREAM\n",
            )
            zf.writestr("ASCII/REAC25Q3.txt", "primaryid$caseid$pt\n1001$100$HYPERKALAEMIA\n2001$200$HYPONATRAEMIA\n3001$300$GYNAECOMASTIA\n4001$400$DIZZINESS\n5001$500$ACNE\n")
            zf.writestr(
                "ASCII/INDI25Q3.txt",
                "primaryid$caseid$indi_drug_seq$indi_pt\n"
                "1001$100$1$HYPERTENSION\n"
                "2001$200$1$CHRONIC KIDNEY DISEASE\n"
                "4001$400$1$HYPERTENSION\n"
                "4001$400$2$CUSHING'S SYNDROME\n"
                "5001$500$1$ACNE\n",
            )
            zf.writestr("ASCII/OUTC25Q3.txt", "primaryid$caseid$outc_cod\n1001$100$OT\n")
            zf.writestr(
                "ASCII/THER25Q3.txt",
                "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n"
                "1001$100$1$20250901$20251001\n"
                "4001$400$1$20250901$20251011\n"
                "4001$400$2$20251005$20251011\n",
            )
        with zipfile.ZipFile(z2, "w") as zf:
            zf.writestr(
                "ASCII/DEMO25Q4.txt",
                "primaryid$caseid$caseversion$event_dt$init_fda_dt$fda_dt$age$age_cod$sex$occp_cod$occr_country$reporter_country\n"
                "1002$100$2$20251015$20251020$20251115$68$YR$M$MD$US$US\n",
            )
            zf.writestr("ASCII/DRUG25Q4.txt", "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai$route$dose_form\n1002$100$1$PS$BAXFENDY$BAXDROSTAT$Topical$TABLET\n")
            zf.writestr("ASCII/REAC25Q4.txt", "primaryid$caseid$pt\n1002$100$HYPONATRAEMIA\n")
            zf.writestr("ASCII/INDI25Q4.txt", "primaryid$caseid$indi_drug_seq$indi_pt\n1002$100$1$HYPERTENSION\n")
            zf.writestr("ASCII/OUTC25Q4.txt", "primaryid$caseid$outc_cod\n1002$100$HO\n")
            zf.writestr("ASCII/THER25Q4.txt", "primaryid$caseid$dsg_drug_seq$start_dt$end_dt\n1002$100$1$20250901$20251001\n")
            zf.writestr("DELETED/DELETE25Q4.txt", "300\n999999\n")

        syn_cases, syn_audit = stream_faers_archives([z1, z2])
        assert syn_audit["delete_file_unique_caseids"] == 2
        assert syn_audit["deleted_caseids_matched_in_demo"] == 1
        assert syn_audit["deleted_demo_rows_removed"] == 1
        assert syn_audit["unique_surviving_cases"] == 4
        assert "1002" in syn_cases and "1001" not in syn_cases and "3001" not in syn_cases
        assert syn_cases["2001"]["occr_country_cat"] == "Known_NonUS"
        assert syn_cases["4001"]["occr_country_cat"] == "Supranational_EU"
        syn_ps, excl = build_ps_cohort_frame(syn_cases)
        assert "5001" not in set(syn_ps["primaryid"]) and excl["spiro_fdc_or_topical_excluded"] == 1
        r4001 = syn_ps[syn_ps["primaryid"] == "4001"].iloc[0]
        assert int(r4001["indi_seq_cardiorenal"]) == 1 and int(r4001["indi_seq_cushings"]) == 0
        syn_dur = compute_ther_durations(syn_cases, syn_ps[syn_ps["primaryid"] == "4001"], save_csv=False)
        b_dur = syn_dur[(syn_dur["drug_arm"] == "BAXDROSTAT") & (syn_dur["stratum"] == "All_PS_Pooled")].iloc[0]
        assert float(b_dur["start_to_stop_median_days"]) == 40.0

    print("[PASS] Embedded FAERS production unit tests (DELETE 3-tier, dedup, FDC/topical isolation, oral-Topical preservation, ISO-2/NA/EU/ZZ, PS DRUG_SEQ INDI+THER, OpenFDA error handling)")


# ---------------------------------------------------------------------------
# 5. Statistics: Exact Fisher + Separation-Pruned Binomial IRLS GLM
# ---------------------------------------------------------------------------
def fisher_or_ci(a: int, b: int, c: int, d: int) -> dict[str, float]:
    _, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    if a == 0 or b == 0 or c == 0 or d == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_val = (aa * dd) / (bb * cc)
        se = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    else:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(or_val) - 1.95996398454 * se)
    ci_hi = math.exp(math.log(or_val) + 1.95996398454 * se)
    prop_exp = a / (a + b) if (a + b) > 0 else np.nan
    prop_ref = c / (c + d) if (c + d) > 0 else np.nan
    return {
        "or": or_val, "ci_lo": ci_lo, "ci_hi": ci_hi, "p": float(p),
        "pct_exp": prop_exp * 100.0, "pct_ref": prop_ref * 100.0,
        "prop_ratio": (prop_exp / prop_ref) if (prop_ref and prop_ref > 0) else np.nan,
    }


def fit_binomial_irls(df: pd.DataFrame, y_col: str, exposure_col: str, covariates: list[str]) -> dict[str, Any]:
    """Tightly converged binomial IRLS GLM (tol=1e-10, max |grad| < 1e-6, pre-fit 2x2 zero-cell &
    multivariate nuisance-covariate separation pruning, NEVER pruning exposure, max |beta| < 15.0,
    max SE < 10.0, post-outcome hospitalization excluded).
    """
    y = df[y_col].to_numpy(dtype=float)
    exp = df[exposure_col].to_numpy(dtype=float)
    if int(y.sum()) < 10 or int(exp.sum()) < 10 or int((1.0 - exp).sum()) < 10:
        return {
            "converged": False, "status": "insufficient_events", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Insufficient events (<10)",
        }

    e11 = int(((y == 1.0) & (exp == 1.0)).sum())
    e01 = int(((y == 0.0) & (exp == 1.0)).sum())
    e10 = int(((y == 1.0) & (exp == 0.0)).sum())
    e00 = int(((y == 0.0) & (exp == 0.0)).sum())
    if min(e11, e01, e10, e00) == 0:
        return {
            "converged": False, "status": "separated_exposure", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
            "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
            "retained_covariates": "", "pruned_separating_covariates": "", "note": "Primary exposure 2x2 zero cell",
        }

    kept_covs: list[str] = []
    pruned_sep: list[str] = []
    X_cur = np.column_stack([np.ones(len(df), dtype=float), exp])
    cur_rank = int(np.linalg.matrix_rank(X_cur))

    for cov in covariates:
        vals = df[cov].to_numpy(dtype=float)
        if np.std(vals) <= 1e-6:
            continue
        if set(np.unique(vals)).issubset({0.0, 1.0}):
            c11 = int(((y == 1.0) & (vals == 1.0)).sum())
            c01 = int(((y == 0.0) & (vals == 1.0)).sum())
            c10 = int(((y == 1.0) & (vals == 0.0)).sum())
            c00 = int(((y == 0.0) & (vals == 0.0)).sum())
            if min(c11, c01, c10, c00) == 0:
                pruned_sep.append(cov)
                continue
            if vals.sum() < 10 or (len(vals) - vals.sum()) < 10:
                continue
        cand = np.column_stack([X_cur, vals])
        if int(np.linalg.matrix_rank(cand)) <= cur_rank:
            continue
        X_cur = cand
        cur_rank += 1
        kept_covs.append(cov)

    for _ in range(len(kept_covs) + 1):
        X_cols = [exposure_col] + kept_covs
        X = sm.add_constant(df[X_cols].astype(float), has_constant="add")
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial())
            res = model.fit(method="IRLS", maxiter=100, tol=1e-10)
            mu = res.mu
            grad = X.to_numpy(dtype=float).T @ (y - mu)
            max_grad = float(np.max(np.abs(grad)))
            params = res.params
            bse = res.bse
            max_beta = float(np.max(np.abs(params.values)))
            max_se = float(np.max(bse.values))
            nuisance_bad = [
                c for c in kept_covs
                if (not np.isfinite(params[c])) or (not np.isfinite(bse[c])) or abs(float(params[c])) >= 15.0 or float(bse[c]) >= 10.0
            ]
            if nuisance_bad:
                for nb in nuisance_bad:
                    kept_covs.remove(nb)
                    pruned_sep.append(f"{nb}(mv_sep)")
                continue
            exp_beta = float(params[exposure_col])
            exp_se = float(bse[exposure_col])
            exp_p = float(res.pvalues[exposure_col])
            ok = (
                bool(res.converged)
                and np.isfinite(exp_beta)
                and np.isfinite(exp_se)
                and max_grad < 1e-6
                and max_beta < 15.0
                and max_se < 10.0
            )
            if not ok:
                return {
                    "converged": False, "status": "failed_convergence", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                    "adj_p": np.nan, "max_abs_grad": max_grad, "max_abs_beta": max_beta, "max_se": max_se,
                    "retained_covariates": ";".join(kept_covs), "pruned_separating_covariates": ";".join(pruned_sep),
                    "note": "Failed strict IRLS convergence/separation criteria",
                }
            return {
                "converged": True,
                "status": "converged",
                "adj_or": math.exp(exp_beta),
                "adj_ci_lo": math.exp(exp_beta - 1.95996398454 * exp_se),
                "adj_ci_hi": math.exp(exp_beta + 1.95996398454 * exp_se),
                "adj_p": exp_p,
                "max_abs_grad": max_grad,
                "max_abs_beta": max_beta,
                "max_se": max_se,
                "retained_covariates": ";".join(kept_covs),
                "pruned_separating_covariates": ";".join(pruned_sep),
                "note": "Converged binomial IRLS (post-outcome hospitalization excluded)",
            }
        except Exception as exc:
            if kept_covs:
                pruned_sep.append(f"{kept_covs.pop()}(fit_err)")
                continue
            return {
                "converged": False, "status": "fit_error", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
                "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
                "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
                "note": f"Fit error: {exc}",
            }
    return {
        "converged": False, "status": "pruned_out", "adj_or": np.nan, "adj_ci_lo": np.nan, "adj_ci_hi": np.nan,
        "adj_p": np.nan, "max_abs_grad": np.nan, "max_abs_beta": np.nan, "max_se": np.nan,
        "retained_covariates": "", "pruned_separating_covariates": ";".join(pruned_sep),
        "note": "Exhausted covariate pruning",
    }


def run_contrasts_and_combos(ps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    contrasts = [
        ("Baxdrostat_vs_Finerenone", "BAXDROSTAT", "FINERENONE"),
        ("Baxdrostat_vs_Spironolactone", "BAXDROSTAT", "SPIRONOLACTONE"),
        ("Baxdrostat_vs_Osilodrostat", "BAXDROSTAT", "OSILODROSTAT"),
        ("Finerenone_vs_Spironolactone", "FINERENONE", "SPIRONOLACTONE"),
        ("Finerenone_vs_Eplerenone", "FINERENONE", "EPLERENONE"),
    ]
    strata_defs = [
        ("Global_PS", lambda d: d),
        ("HCP_Only", lambda d: d[d["hcp_reporter"] == 1]),
        ("Cardiorenal_HTN_CKD_HF", lambda d: d[d["indi_seq_cardiorenal"] == 1]),
        ("No_Concomitant_SGLT2i", lambda d: d[d["has_sglt2i"] == 0]),
        ("US_REPORTER", lambda d: d[d["us_reporter"] == 1]),
        ("Known_NonUS_REPORTER", lambda d: d[d["known_nonus_reporter"] == 1]),
    ]

    res_rows: list[dict[str, Any]] = []
    mv_rows: list[dict[str, Any]] = []

    for c_name, exp_arm, ref_arm in contrasts:
        pair_df = ps_df[ps_df["drug_arm"].isin([exp_arm, ref_arm])].copy()
        pair_df["is_exp"] = (pair_df["drug_arm"] == exp_arm).astype(int)

        for s_name, s_fn in strata_defs:
            sub = s_fn(pair_df).copy()
            n_exp = int((sub["is_exp"] == 1).sum())
            n_ref = int((sub["is_exp"] == 0).sum())
            if n_exp < 5 or n_ref < 5:
                continue

            # Pre-outcome covariates only (exclude outc_ho hospitalization!)
            covs = ["age_ge60", "age_missing", "sex_male", "sex_female", "hcp_reporter", "us_reporter", "has_sglt2i", "has_raasi"]
            if s_name == "HCP_Only":
                covs = [c for c in covs if c != "hcp_reporter"]
            elif s_name in ("US_REPORTER", "Known_NonUS_REPORTER"):
                covs = [c for c in covs if c != "us_reporter"]
            elif s_name == "No_Concomitant_SGLT2i":
                covs = [c for c in covs if c != "has_sglt2i"]

            stratum_records = []
            for ep_name, ep_kind, _ in ENDPOINTS:
                ycol = f"ep__{ep_name}"
                a = int(((sub["is_exp"] == 1) & (sub[ycol] == 1)).sum())
                b = n_exp - a
                c = int(((sub["is_exp"] == 0) & (sub[ycol] == 1)).sum())
                d = n_ref - c
                fres = fisher_or_ci(a, b, c, d)
                glm = fit_binomial_irls(sub, ycol, "is_exp", covs)

                stratum_records.append(
                    {
                        "contrast": c_name,
                        "exp_arm": exp_arm,
                        "ref_arm": ref_arm,
                        "stratum": s_name,
                        "endpoint": ep_name,
                        "endpoint_kind": ep_kind,
                        "n_exp": n_exp,
                        "events_exp": a,
                        "pct_exp": round(fres["pct_exp"], 2),
                        "n_ref": n_ref,
                        "events_ref": c,
                        "pct_ref": round(fres["pct_ref"], 2),
                        "crude_or": round(fres["or"], 4),
                        "crude_ci_lo": round(fres["ci_lo"], 4),
                        "crude_ci_hi": round(fres["ci_hi"], 4),
                        "fisher_p": fres["p"],
                        "irls_status": glm["status"],
                        "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                        "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                        "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                        "adj_p": glm["adj_p"],
                    }
                )
                mv_rows.append(
                    {
                        "contrast": c_name,
                        "stratum": s_name,
                        "endpoint": ep_name,
                        "n_total": len(sub),
                        "events_total": a + c,
                        "converged": glm["converged"],
                        "status": glm["status"],
                        "max_abs_grad": glm["max_abs_grad"],
                        "max_abs_beta": glm["max_abs_beta"],
                        "max_se": glm["max_se"],
                        "retained_covariates": glm["retained_covariates"],
                        "pruned_separating_covariates": glm["pruned_separating_covariates"],
                        "note": glm["note"],
                    }
                )

            # Per-stratum BH FDR adjustment on both Fisher p and converged IRLS adj_p
            sdf_tmp = pd.DataFrame(stratum_records)
            _, q_crude, _, _ = multipletests(sdf_tmp["fisher_p"].values, method="fdr_bh")
            sdf_tmp["crude_q_bh"] = q_crude
            sdf_tmp["adj_q_bh"] = np.nan
            v_adj = sdf_tmp["adj_p"].notna()
            if v_adj.sum() > 0:
                _, q_adj, _, _ = multipletests(sdf_tmp.loc[v_adj, "adj_p"].values, method="fdr_bh")
                sdf_tmp.loc[v_adj, "adj_q_bh"] = q_adj
            res_rows.extend(sdf_tmp.to_dict(orient="records"))

    # Within-arm co-reporting & negative-control calibration (Global_PS + Cardiorenal_HTN_CKD_HF sensitivity)
    combo_rows: list[dict[str, Any]] = []
    combo_exposures = [
        ("SGLT2i_Concomitant", "has_sglt2i", "Cardiorenal_Active_CoMed"),
        ("RAASi_ACEi_ARB_ARNI", "has_raasi", "Cardiorenal_Active_CoMed"),
        ("Loop_Diuretic", "has_loop", "Cardiorenal_Active_CoMed"),
        ("NegCtrl_Levothyroxine", "has_neg_levo", "Negative_Control_CoMed"),
        ("NegCtrl_Pantoprazole", "has_neg_panto", "Negative_Control_CoMed"),
        ("NegCtrl_Atorvastatin", "has_neg_atorva", "Negative_Control_CoMed"),
    ]
    combo_eps = [
        "Hyperkalaemia (Pure PT)",
        "Acute Kidney Injury / eGFR Decreased [Composite]",
        "Hypotension / Syncope [Composite]",
        "Hyponatraemia (Pure PT)",
    ]
    combo_strata = [
        ("Global_PS", lambda d: d),
        ("Cardiorenal_HTN_CKD_HF", lambda d: d[d["indi_seq_cardiorenal"] == 1]),
    ]
    for arm in ("FINERENONE", "SPIRONOLACTONE", "BAXDROSTAT"):
        arm_all = ps_df[ps_df["drug_arm"] == arm].copy()
        for c_strat, cs_fn in combo_strata:
            adf = cs_fn(arm_all).copy()
            if len(adf) < 15:
                continue
            for exp_lbl, exp_col, role in combo_exposures:
                n1 = int((adf[exp_col] == 1).sum())
                n0 = int((adf[exp_col] == 0).sum())
                if n1 < 5 or n0 < 5:
                    continue
                covs = ["age_ge60", "age_missing", "sex_male", "sex_female", "hcp_reporter", "us_reporter"]
                for ep in combo_eps:
                    ycol = f"ep__{ep}"
                    a = int(((adf[exp_col] == 1) & (adf[ycol] == 1)).sum())
                    b = n1 - a
                    c = int(((adf[exp_col] == 0) & (adf[ycol] == 1)).sum())
                    d = n0 - c
                    fres = fisher_or_ci(a, b, c, d)
                    glm = fit_binomial_irls(adf, ycol, exp_col, covs)
                    combo_rows.append(
                        {
                            "drug_arm": arm,
                            "stratum": c_strat,
                            "comed_exposure": exp_lbl,
                            "comed_role": role,
                            "endpoint": ep,
                            "n_with_comed": n1,
                            "events_with_comed": a,
                            "pct_with_comed": round(fres["pct_exp"], 2),
                            "n_without_comed": n0,
                            "events_without_comed": c,
                            "pct_without_comed": round(fres["pct_ref"], 2),
                            "crude_or": round(fres["or"], 4),
                            "crude_ci_lo": round(fres["ci_lo"], 4),
                            "crude_ci_hi": round(fres["ci_hi"], 4),
                            "fisher_p": fres["p"],
                            "irls_status": glm["status"],
                            "adj_or": round(glm["adj_or"], 4) if np.isfinite(glm["adj_or"]) else np.nan,
                            "adj_ci_lo": round(glm["adj_ci_lo"], 4) if np.isfinite(glm["adj_ci_lo"]) else np.nan,
                            "adj_ci_hi": round(glm["adj_ci_hi"], 4) if np.isfinite(glm["adj_ci_hi"]) else np.nan,
                            "adj_p": glm["adj_p"],
                        }
                    )

    res_df = pd.DataFrame(res_rows)
    mv_df = pd.DataFrame(mv_rows)
    combo_df = pd.DataFrame(combo_rows)
    if len(combo_df) > 0:
        combo_df["crude_q_bh"] = np.nan
        combo_df["adj_q_bh"] = np.nan
        for (arm, c_strat), grp_idx in combo_df.groupby(["drug_arm", "stratum"]).groups.items():
            m = combo_df.index.isin(grp_idx)
            _, qc, _, _ = multipletests(combo_df.loc[m, "fisher_p"].values, method="fdr_bh")
            combo_df.loc[m, "crude_q_bh"] = qc
            va = m & combo_df["adj_p"].notna()
            if va.sum() > 0:
                _, qa, _, _ = multipletests(combo_df.loc[va, "adj_p"].values, method="fdr_bh")
                combo_df.loc[va, "adj_q_bh"] = qa

    res_df.to_csv(BASE_DIR / "faers_aldosterone_results.csv", index=False)
    mv_df.to_csv(BASE_DIR / "faers_aldosterone_multivariable_audit.csv", index=False)
    combo_df.to_csv(BASE_DIR / "faers_aldosterone_combo_benchmark.csv", index=False)
    return res_df, mv_df, combo_df


def write_cohort_audit(audit: dict[str, Any], ps_df: pd.DataFrame, excl: dict[str, int]) -> pd.DataFrame:
    rows = []
    for arm in PRIMARY_ARMS:
        sub = ps_df[ps_df["drug_arm"] == arm]
        ages = sub["age_yr"].dropna()
        q_counts = sub["quarter"].value_counts().to_dict()
        q_str = "; ".join(f"{k}:{v}" for k, v in sorted(q_counts.items()))
        rows.append(
            {
                "drug_arm": arm,
                "quarters": audit["quarters"],
                "faers_unique_surviving_cases": audit["unique_surviving_cases"],
                "raw_demo_rows": audit["raw_demo_rows"],
                "delete_unique_caseids": audit["delete_file_unique_caseids"],
                "deleted_caseids_matched_demo": audit["deleted_caseids_matched_in_demo"],
                "deleted_demo_rows_removed": audit["deleted_demo_rows_removed"],
                "dual_ps_overlap_excluded": excl["dual_ps_overlap_excluded"],
                "spiro_fdc_or_topical_excluded": excl["spiro_fdc_or_topical_excluded"],
                "n_ps_exclusive": len(sub),
                "n_hcp": int(sub["hcp_reporter"].sum()),
                "pct_hcp": round(sub["hcp_reporter"].mean() * 100.0, 1) if len(sub) else np.nan,
                "n_us_reporter": int(sub["us_reporter"].sum()),
                "pct_us_reporter": round(sub["us_reporter"].mean() * 100.0, 1) if len(sub) else np.nan,
                "n_known_nonus_reporter": int(sub["known_nonus_reporter"].sum()),
                "n_cardiorenal_ps_seq": int(sub["indi_seq_cardiorenal"].sum()),
                "pct_cardiorenal_ps_seq": round(sub["indi_seq_cardiorenal"].mean() * 100.0, 1) if len(sub) else np.nan,
                "n_derm_noncr_ps_seq": int(sub["indi_seq_derm_noncr"].sum()),
                "n_cushings_ps_seq": int(sub["indi_seq_cushings"].sum()),
                "n_ascites_liver_ps_seq": int(sub["indi_seq_ascites_liver"].sum()),
                "n_with_sglt2i": int(sub["has_sglt2i"].sum()),
                "n_with_raasi": int(sub["has_raasi"].sum()),
                "median_age_yr": round(float(ages.median()), 1) if len(ages) else np.nan,
                "pct_female_known": round((sub["sex_female"].sum() / max(1, sub["sex_female"].sum() + sub["sex_male"].sum())) * 100.0, 1),
                "raw_ps_drug_rows": audit["raw_ps_drug_rows"].get(arm, 0),
                "route_topical_miscoded_rows": audit["route_topical_miscoded_ps"].get(arm, 0),
                "nonoral_other_route_rows": "; ".join(f"{k}:{v}" for k, v in sorted(audit["nonoral_route_ps"].get(arm, {}).items())),
                "quarter_distribution": q_str,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "faers_aldosterone_cohort_audit.csv", index=False)
    return df


def main() -> None:
    run_unit_tests()
    lbl_df = audit_dailymed_and_drugsfda()
    zips = ensure_faers_zips(FAERS_DIR, QUARTERS)
    cases, audit = stream_faers_archives(zips)
    ps_df, excl = build_ps_cohort_frame(cases)
    cohort_df = write_cohort_audit(audit, ps_df, excl)
    dur_df = compute_ther_durations(cases, ps_df, save_csv=True)
    res_df, mv_df, combo_df = run_contrasts_and_combos(ps_df)

    print(f"\n[PASS] Pillar 2B: FAERS N={audit['unique_surviving_cases']:,} surviving unique cases | PS exclusive arms={len(ps_df):,}")
    print("\n=== Cohort Audit ===")
    print(cohort_df[["drug_arm", "n_ps_exclusive", "pct_hcp", "pct_us_reporter", "pct_cardiorenal_ps_seq", "n_derm_noncr_ps_seq", "n_cushings_ps_seq", "n_with_sglt2i", "median_age_yr", "quarter_distribution"]].to_string(index=False))

    print("\n=== Key Global_PS & Cardiorenal_HTN_CKD_HF Headline Results ===")
    for cname in ["Baxdrostat_vs_Finerenone", "Baxdrostat_vs_Osilodrostat", "Finerenone_vs_Spironolactone", "Baxdrostat_vs_Spironolactone"]:
        sub = res_df[(res_df["contrast"] == cname) & (res_df["stratum"].isin(["Global_PS", "Cardiorenal_HTN_CKD_HF"]))]
        sig = sub[(sub["fisher_p"] < 0.05) | (sub["endpoint"].str.contains("Hyperkalaemia|Hyponatraemia|Adrenal|Gynaecomastia|Kidney|Hypotension"))]
        print(f"\n--- {cname} ---")
        print(sig[["stratum", "endpoint", "events_exp", "pct_exp", "events_ref", "pct_ref", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_q_bh", "irls_status"]].to_string(index=False))

    print("\n=== Within-Arm Co-Reporting & Negative-Control Calibration ===")
    print(combo_df[["drug_arm", "stratum", "comed_exposure", "endpoint", "n_with_comed", "events_with_comed", "pct_with_comed", "pct_without_comed", "crude_or", "adj_or", "adj_ci_lo", "adj_ci_hi", "adj_p", "adj_q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
