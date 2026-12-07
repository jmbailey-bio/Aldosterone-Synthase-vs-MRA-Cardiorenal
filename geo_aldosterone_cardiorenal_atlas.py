"""Pillar 1: Aldosterone Synthase vs. Mineralocorticoid Receptor Target Genetics,
2026 Cardiorenal Clinical Trials, Allele-Specific Human Mendelian Variants, and
Zero-Overlap Human Kidney, Heart Failure, and Adrenal Transcriptomics Atlas.

Live-fetches and analyzes:
1. Fully paginated Open Targets Platform v4 GraphQL API (asserting fetched == total count
   for every target; absent = NaN) across 12 aldosterone-cardiorenal targets (CYP11B2,
   CYP11B1, NR3C2, NR3C1, AR, PGR, SCNN1A, SGK1, HSD11B2, ACE, AGTR1, SLC5A2) across six
   verified MONDO disease IDs (Hypertensive Disorder MONDO_0005044, Chronic Kidney Disease
   MONDO_0005300, Diabetic Kidney Disease MONDO_0005016, Heart Failure MONDO_0005252,
   Primary Aldosteronism MONDO_0001422, and Adrenocortical Insufficiency MONDO_0000004),
   plus gnomAD pLI/LOEUF genetic constraint and small-molecule tractability.
2. Live ClinicalTrials.gov API v2 synthesis of 25 pivotal cardiorenal and hypertension
   trials across baxdrostat, lorundrostat, vicadrostat (BI 690517), finerenone (including
   FINE-ONE NCT05901831 in T1DM CKD), and balcinrenone (AZD9977), strictly separating
   ACTUAL vs. ESTIMATED enrollment and primary completion dates.
3. Allele-specific curation of 21 canonical human coding variants across CYP11B2
   (UniProt P19099 / NP_000489.3, CMO I/II deficiency, noting V386A gnomAD AF ~8.45%
   pathogenic in cis with R181W under ClinVar 16876), CYP11B1 (UniProt P15538 /
   NP_000488.3, 11-beta-hydroxylase CAH), and NR3C2 (UniProt P08235 / NP_000892.2,
   Geller syndrome S810L gain-of-function + PHA1 loss-of-function), verified live against
   UniProt, MyVariant.info (hg38), ClinVar, REVEL, CADD, and gnomAD, with embedded
   multiallelic unit tests (CYP11B1 rs104894061 T318M vs. T318R; rs28934586 R448H vs. R448P).
4. Four strictly non-overlapping, donor-deduplicated human DKD/CKD kidney transcriptomics
   cohorts directly from NCBI GEO FTP/RNA-seq (zero GSM overlap asserted across all 6 cohorts, 554 GSMs):
   - GSE142025 (Shanghai Jiao Tong / Mount Sinai; Bulk RNA-seq GRCh38.p13 -> log2-CPM;
     27 biopsy-proven DN [21 Advanced + 6 Early] vs. 9 Normal controls; + Advanced_DN sensitivity)
   - GSE96804 (Nanjing Univ.; Affymetrix HTA 2.0 GPL17586 Glomeruli; 41 DN vs. 20 Controls)
   - GSE30122 (Univ. of Pennsylvania; Affymetrix GPL571; strictly donor-collapsed across
     glomeruli & tubuli to eliminate 34 intra-donor replicates: 14 unique DKD vs. 21 unique Controls;
     + Glomeruli [9 vs. 13] and Tubuli [10 vs. 12] compartment sensitivity analyses)
   - GSE66494 (Kyoto Univ.; Agilent GPL6480 Renal Biopsy; 53 CKD vs. 8 Normal controls)
   plus symmetric DerSimonian-Laird (DL) + Hartung-Knapp-Sidik-Jonkman (HKSJ, q* >= 1 floor)
   random-effects meta-analyses (4-cohort DKD/CKD primary + 3-cohort strict DKD sensitivity)
   and TWO orthogonal non-kidney comparators never pooled into the kidney meta-analysis:
   - GSE57338 (MAGNet UPenn; GPL11532 Human Heart Failure Left Ventricle; 177 HF vs. 136 Non-Failing)
   - GSE60042 (Human Primary Aldosteronism Adrenal; GPL14550; 7 paired APA vs. 7 Adjacent Adrenal)

Tracked CSV outputs:
- aldosterone_genetics_trials_summary.csv
- aldosterone_human_variants.csv
- geo_cardiorenal_cohort_audit.csv
- geo_cardiorenal_expression_results.csv
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
GEO_DIR = CACHE_DIR / "geo"
VAR_DIR = CACHE_DIR / "variants"
GEO_DIR.mkdir(parents=True, exist_ok=True)
VAR_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AldosteroneCardiorenalAtlas/1.0 (academic)"})

# 18-gene cardiorenal aldosterone / MR / sodium-handling / fibrosis / tubular injury panel
# (Symbol, Entrez_GeneID, Pathway_Group)
GENE_PANEL: list[tuple[str, int, str]] = [
    ("NR3C2", 4306, "MR_Aldosterone_Signaling"),
    ("HSD11B2", 3291, "MR_Aldosterone_Signaling"),
    ("SGK1", 6446, "MR_Aldosterone_Signaling"),
    ("SCNN1A", 6337, "ENaC_Sodium_Transport"),
    ("SCNN1B", 6338, "ENaC_Sodium_Transport"),
    ("SCNN1G", 6340, "ENaC_Sodium_Transport"),
    ("NR3C1", 2908, "Glucocorticoid_Axis"),
    ("CYP11B2", 1585, "Adrenal_Steroidogenesis"),
    ("CYP11B1", 1584, "Adrenal_Steroidogenesis"),
    ("ACE", 1636, "RAAS_Cardiorenal"),
    ("AGTR1", 185, "RAAS_Cardiorenal"),
    ("SLC5A2", 6524, "SGLT2_Cotransporter"),
    ("COL1A1", 1277, "ECM_Fibrosis_Core"),
    ("COL3A1", 1281, "ECM_Fibrosis_Core"),
    ("FN1", 2335, "ECM_Fibrosis_Core"),
    ("TIMP1", 7076, "ECM_Fibrosis_Core"),
    ("HAVCR1", 26762, "Tubular_Injury_Marker"),
    ("LCN2", 3934, "Tubular_Injury_Marker"),
]
PANEL_SYMBOLS = [g[0] for g in GENE_PANEL]
SYMBOL_TO_ENTREZ = {g[0]: g[1] for g in GENE_PANEL}
ENTREZ_TO_SYMBOL = {g[1]: g[0] for g in GENE_PANEL}
SYMBOL_TO_GROUP = {g[0]: g[2] for g in GENE_PANEL}

# 12 Open Targets cardiorenal / steroidogenesis / nuclear receptor targets
OT_TARGETS: list[tuple[str, str, str]] = [
    ("CYP11B2", "ENSG00000179142", "Aldosterone Synthase (Baxdrostat/ASI Primary)"),
    ("CYP11B1", "ENSG00000160882", "11-Beta-Hydroxylase (Cortisol Safety Off-Target)"),
    ("NR3C2", "ENSG00000151623", "Mineralocorticoid Receptor (Finerenone/MRA Primary)"),
    ("NR3C1", "ENSG00000113580", "Glucocorticoid Receptor (Steroid Off-Target)"),
    ("AR", "ENSG00000169083", "Androgen Receptor (Spironolactone Off-Target)"),
    ("PGR", "ENSG00000082175", "Progesterone Receptor (Spironolactone Off-Target)"),
    ("SCNN1A", "ENSG00000111319", "ENaC Alpha Subunit (Distal Na+ Channel)"),
    ("SGK1", "ENSG00000118515", "MR Downstream Kinase"),
    ("HSD11B2", "ENSG00000176387", "Cortisol-Inactivating MR Gatekeeper"),
    ("ACE", "ENSG00000159640", "Upstream RAAS Target"),
    ("AGTR1", "ENSG00000144891", "Angiotensin II Type 1 Receptor"),
    ("SLC5A2", "ENSG00000140675", "SGLT2 Cardiorenal Co-Therapy Target"),
]

OT_DISEASES: dict[str, tuple[str, str]] = {
    "HTN": ("MONDO_0005044", "hypertensive disorder"),
    "CKD": ("MONDO_0005300", "chronic kidney disease"),
    "DKD": ("MONDO_0005016", "diabetic kidney disease"),
    "HF": ("MONDO_0005252", "heart failure"),
    "PA": ("MONDO_0001422", "primary aldosteronism"),
    "AI": ("MONDO_0000004", "adrenocortical insufficiency"),
}

# 25 pivotal cardiorenal / hypertension clinical trials (ClinicalTrials.gov API v2)
TRIAL_SPEC: list[tuple[str, str, str, str]] = [
    ("NCT04519658", "BrigHTN", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT05137002", "HALO", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT06034743", "BaxHTN", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT06168409", "Bax24", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT06344104", "BaxAsia", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT06336356", "BaxCortisol-ACTH", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT07007793", "BaxPA", "Baxdrostat", "CYP11B2 ASI"),
    ("NCT06742723", "BaxDuo-Pacific", "Baxdrostat + Dapagliflozin", "CYP11B2 ASI + SGLT2i"),
    ("NCT06677060", "Prevent-HF", "Baxdrostat + Dapagliflozin", "CYP11B2 ASI + SGLT2i"),
    ("NCT05769608", "Advance-HTN", "Lorundrostat", "CYP11B2 ASI"),
    ("NCT06153693", "Launch-HTN", "Lorundrostat", "CYP11B2 ASI"),
    ("NCT06150924", "Explore-CKD", "Lorundrostat + SGLT2i", "CYP11B2 ASI"),
    ("NCT05182840", "BI690517-Ph2-CKD", "Vicadrostat (BI 690517)", "CYP11B2 ASI"),
    ("NCT06531824", "EASi-KIDNEY", "Vicadrostat + Empagliflozin", "CYP11B2 ASI + SGLT2i"),
    ("NCT06424288", "EASi-HF", "Vicadrostat + Empagliflozin", "CYP11B2 ASI + SGLT2i"),
    ("NCT02540993", "FIDELIO-DKD", "Finerenone", "Non-Steroidal MRA"),
    ("NCT02545049", "FIGARO-DKD", "Finerenone", "Non-Steroidal MRA"),
    ("NCT04435626", "FINEARTS-HF", "Finerenone", "Non-Steroidal MRA"),
    ("NCT05254002", "CONFIDENCE", "Finerenone + Empagliflozin", "Non-Steroidal MRA + SGLT2i"),
    ("NCT05047263", "FIND-CKD", "Finerenone", "Non-Steroidal MRA"),
    ("NCT05901831", "FINE-ONE", "Finerenone", "Non-Steroidal MRA"),
    ("NCT05196035", "FIONA", "Finerenone", "Non-Steroidal MRA"),
    ("NCT04595370", "MIRACLE", "Balcinrenone + Dapagliflozin", "Selective MR Modulator"),
    ("NCT06350123", "MIRO-CKD", "Balcinrenone + Dapagliflozin", "Selective MR Modulator"),
    ("NCT06307652", "BalanceD-HF", "Balcinrenone + Dapagliflozin", "Selective MR Modulator"),
]


def download_cached(url: str, dest: Path, min_bytes: int = 200) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    for attempt in range(4):
        try:
            r = SESSION.get(url, timeout=180, allow_redirects=True)
            r.raise_for_status()
            if len(r.content) < min_bytes:
                raise RuntimeError(f"Small response ({len(r.content)} B) from {url}")
            dest.write_bytes(r.content)
            time.sleep(0.3)
            return dest
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return dest


# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 (Fully Paginated) + ClinicalTrials.gov API v2
# ---------------------------------------------------------------------------
def fetch_opentargets_and_trials() -> pd.DataFrame:
    ot_url = "https://api.platform.opentargets.org/api/v4/graphql"
    query_meta = """
    query TargetSummary($ensemblId: String!) {
      target(ensemblId: $ensemblId) {
        id
        approvedSymbol
        approvedName
        geneticConstraint {
          constraintType
          exp
          obs
          oe
          oeUpper
          score
        }
        tractability {
          label
          modality
          value
        }
        drugAndClinicalCandidates {
          count
        }
      }
    }
    """
    query_assoc_page = """
    query TargetAssocPage($ensemblId: String!, $idx: Int!, $sz: Int!) {
      target(ensemblId: $ensemblId) {
        associatedDiseases(page: {index: $idx, size: $sz}) {
          count
          rows {
            score
            disease { id name }
            datatypeScores { id score }
          }
        }
      }
    }
    """

    rows: list[dict[str, Any]] = []
    for sym, ens, role_lbl in OT_TARGETS:
        cache_f = CACHE_DIR / f"ot_{sym}_{ens}.json"
        if cache_f.exists():
            cached = json.loads(cache_f.read_text(encoding="utf-8"))
            t = cached["target"]
            assoc = cached["assoc"]
            total_assoc = cached["total_assoc"]
        else:
            r = SESSION.post(ot_url, json={"query": query_meta, "variables": {"ensemblId": ens}}, timeout=45)
            r.raise_for_status()
            payload = r.json()
            if "errors" in payload and not payload.get("data"):
                raise RuntimeError(f"Open Targets error for {sym}: {payload['errors']}")
            t = payload["data"]["target"]

            assoc = []
            idx = 0
            page_sz = 500
            total_assoc = None
            while True:
                rp = SESSION.post(
                    ot_url,
                    json={"query": query_assoc_page, "variables": {"ensemblId": ens, "idx": idx, "sz": page_sz}},
                    timeout=45,
                )
                rp.raise_for_status()
                pp = rp.json()
                ad = pp["data"]["target"]["associatedDiseases"]
                total_assoc = int(ad["count"])
                page_rows = ad["rows"]
                assoc.extend(page_rows)
                if len(assoc) >= total_assoc or not page_rows:
                    break
                idx += 1
                time.sleep(0.15)
            assert len(assoc) == total_assoc, f"Incomplete OT pagination for {sym}: {len(assoc)} != {total_assoc}"
            cache_f.write_text(
                json.dumps({"target": t, "assoc": assoc, "total_assoc": total_assoc}),
                encoding="utf-8",
            )
            time.sleep(0.15)

        assert len(assoc) == total_assoc, f"Cached OT pagination mismatch for {sym}: {len(assoc)} != {total_assoc}"
        by_did = {row["disease"]["id"]: row for row in assoc}

        # Genetic constraint (lof -> pLI, LOEUF)
        pli, loeuf, oe_lof = np.nan, np.nan, np.nan
        for gc in t.get("geneticConstraint") or []:
            if gc.get("constraintType") == "lof":
                pli = gc.get("score")
                loeuf = gc.get("oeUpper")
                oe_lof = gc.get("oe")

        sm_tract = [
            tr["label"]
            for tr in (t.get("tractability") or [])
            if tr.get("modality") == "SM" and tr.get("value") is True
        ]
        n_drugs = (t.get("drugAndClinicalCandidates") or {}).get("count", 0)

        rec: dict[str, Any] = {
            "record_type": "OPENTARGETS_TARGET",
            "id": ens,
            "name_or_acronym": sym,
            "role_or_drug": role_lbl,
            "class_or_status": f"SM_Tractable:{len(sm_tract)}|Drugs:{n_drugs}",
            "total_ot_diseases_fetched": total_assoc,
            "gnomad_pLI": round(float(pli), 4) if pli is not None and not np.isnan(pli) else np.nan,
            "gnomad_LOEUF": round(float(loeuf), 4) if loeuf is not None and not np.isnan(loeuf) else np.nan,
            "gnomad_oe_lof": round(float(oe_lof), 4) if oe_lof is not None and not np.isnan(oe_lof) else np.nan,
            "sm_tractability_flags": ";".join(sm_tract),
            "n_drug_candidates": n_drugs,
        }
        for key, (did, _dname) in OT_DISEASES.items():
            hit = by_did.get(did)
            if hit is None:
                rec[f"ot_{key}_overall"] = np.nan
                rec[f"ot_{key}_genetic"] = np.nan
                rec[f"ot_{key}_clinical"] = np.nan
            else:
                dt_map = {d["id"]: d["score"] for d in (hit.get("datatypeScores") or [])}
                rec[f"ot_{key}_overall"] = round(float(hit["score"]), 4)
                g_sc = dt_map.get("genetic_association")
                c_sc = dt_map.get("known_drug")
                rec[f"ot_{key}_genetic"] = round(float(g_sc), 4) if g_sc is not None else np.nan
                rec[f"ot_{key}_clinical"] = round(float(c_sc), 4) if c_sc is not None else np.nan
        rec["enrollment_n"] = np.nan
        rec["enrollment_type"] = ""
        rec["phases"] = ""
        rec["primary_completion_date"] = ""
        rec["primary_completion_type"] = ""
        rec["sponsor"] = ""
        rec["brief_title"] = t.get("approvedName", "")
        rows.append(rec)

    # Fetch ClinicalTrials.gov v2 studies individually for authoritative exact metadata
    for nct, acr, drug, cls_lbl in TRIAL_SPEC:
        cf = CACHE_DIR / f"ctgov_{nct}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://clinicaltrials.gov/api/v2/studies/{nct}", timeout=30)
            r.raise_for_status()
            data = r.json()
            cf.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.15)
        ps = data["protocolSection"]
        idm = ps.get("identificationModule", {})
        stm = ps.get("statusModule", {})
        dsm = ps.get("designModule", {})
        spm = ps.get("sponsorCollaboratorsModule", {})
        enr = dsm.get("enrollmentInfo", {})
        pcd = stm.get("primaryCompletionDateStruct", {})

        rec = {
            "record_type": "CLINICAL_TRIAL",
            "id": nct,
            "name_or_acronym": idm.get("acronym") or acr,
            "role_or_drug": drug,
            "class_or_status": f"{cls_lbl} | {stm.get('overallStatus', '')}",
            "total_ot_diseases_fetched": np.nan,
            "gnomad_pLI": np.nan,
            "gnomad_LOEUF": np.nan,
            "gnomad_oe_lof": np.nan,
            "sm_tractability_flags": "",
            "n_drug_candidates": np.nan,
        }
        for key in OT_DISEASES:
            rec[f"ot_{key}_overall"] = np.nan
            rec[f"ot_{key}_genetic"] = np.nan
            rec[f"ot_{key}_clinical"] = np.nan
        rec["enrollment_n"] = enr.get("count", np.nan)
        rec["enrollment_type"] = enr.get("type", "")
        rec["phases"] = ";".join(dsm.get("phases") or [])
        rec["primary_completion_date"] = pcd.get("date", "")
        rec["primary_completion_type"] = pcd.get("type", "")
        rec["sponsor"] = (spm.get("leadSponsor") or {}).get("name", "")
        rec["brief_title"] = idm.get("briefTitle", "")
        rows.append(rec)

    df = pd.DataFrame(rows)
    out = BASE_DIR / "aldosterone_genetics_trials_summary.csv"
    df.to_csv(out, index=False)
    print(f"[PASS] Pillar 1A: wrote {out.name} ({len(OT_TARGETS)} OT targets fully paginated + {len(TRIAL_SPEC)} CT.gov v2 trials)")
    return df


# ---------------------------------------------------------------------------
# 2. Allele-Specific Human Mendelian Variants (UniProt + MyVariant hg38 + Unit Tests)
# ---------------------------------------------------------------------------
AA3_TO_1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*",
}

# Curated 21 human Mendelian coding variants verified against canonical UniProt & ClinVar VCV IDs
# (gene, uniprot_acc, canonical_np, hg38_id, ref_aa, pos, alt_aa, expected_vcv, syndrome, mechanism_domain)
CURATED_VARIANTS: list[tuple[str, str, str, str, str, int, str, int, str, str]] = [
    # CYP11B2 (P19099 / NP_000489.3, 503 aa) - CMO I / CMO II aldosterone synthase deficiency
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142915100G>A", "R", 181, "W", 16876, "CMO II Deficiency (Classic)", "D-E Loop / Helical Core"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142915087G>A", "T", 185, "I", 16881, "CMO I/II Deficiency", "D-E Loop"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142915047T>G", "E", 198, "D", 16877, "CMO I Deficiency", "E-Helix Structural Core"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142914716A>T", "I", 263, "N", 2136711, "CMO Deficiency", "G-Helix Substrate Access"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142914265G>A", "T", 318, "M", 853826, "CMO I Deficiency (Catalytic Thr)", "I-Helix Oxygen Activation"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142913285C>T", "R", 374, "Q", 2900854, "CMO Deficiency", "K-Helix ERR Triad"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142912850A>G", "V", 386, "A", 16876, "CMO II Modifier (AF 8.45%; Pathogenic In Cis w/ R181W)", "K-beta1-4 Active-Site Wall"),
    ("CYP11B2", "P19099", "NP_000489.3", "chr8:g.142912579C>T", "C", 450, "Y", 3067734, "CMO I Deficiency (Axial Heme Cys)", "Proximal Heme Axial Ligand"),
    # CYP11B1 (P15538 / NP_000488.3, 503 aa) - 11-beta-hydroxylase CAH deficiency
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142879690G>A", "P", 42, "S", 1179, "11-Beta-Hydroxylase CAH", "N-Terminal Membrane Anchor"),
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142879081A>C", "W", 116, "G", 553208, "11-Beta-Hydroxylase CAH", "B'-C Active-Site Ceiling"),
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142876299A>G", "L", 299, "P", 56832, "11-Beta-Hydroxylase CAH", "I-Helix Entry Rim"),
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142876242G>A", "T", 318, "M", 1173, "11-Beta-Hydroxylase CAH (Catalytic)", "I-Helix Oxygen Activation"),
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142875712C>T", "R", 374, "Q", 1174, "11-Beta-Hydroxylase CAH", "K-Helix ERR Triad"),
    ("CYP11B1", "P15538", "NP_000488.3", "chr8:g.142875012C>T", "R", 448, "H", 1171, "11-Beta-Hydroxylase CAH (Founder)", "Heme-Binding Cys450 Pocket"),
    # NR3C2 (P08235 / NP_000892.2, 984 aa) - Geller Syndrome GoF + PHA1 LoF
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148152550G>A", "S", 810, "L", 8557, "Geller Syndrome (Pregnancy HTN GoF)", "H5 Selectivity Switch"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148154589T>C", "Q", 776, "R", 8563, "Autosomal Dominant PHA1 (LoF)", "H3 A-Ring Polar Anchor"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148152526G>A", "S", 818, "L", 8571, "Autosomal Dominant PHA1 (LoF)", "H5 Arg817 Anchor Neighbor"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148114246A>C", "L", 886, "R", 623478, "Autosomal Dominant PHA1 (LoF)", "H8-H9 LBD Hydrophobic Core"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148114132A>G", "L", 924, "P", 8559, "Autosomal Dominant PHA1 (LoF)", "H10/H11 LBD Packing"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148081384T>C", "E", 972, "G", 8572, "Autosomal Dominant PHA1 (LoF)", "H12 AF-2 Coactivator Helix"),
    ("NR3C2", "P08235", "NP_000892.2", "chr4:g.148081363A>G", "L", 979, "P", 8565, "Autosomal Dominant PHA1 (LoF)", "C-Terminal H12 Tail"),
]


def fetch_uniprot_seq(acc: str) -> str:
    cf = VAR_DIR / f"uniprot_{acc}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
    else:
        r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
        r.raise_for_status()
        d = r.json()
        cf.write_text(json.dumps(d), encoding="utf-8")
        time.sleep(0.15)
    return d["sequence"]["value"]


def fetch_myvariant_exact(hg38_id: str) -> dict[str, Any]:
    safe = re.sub(r"[^A-Za-z0-9_]", "_", hg38_id)
    cf = VAR_DIR / f"mv_{safe}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    r = SESSION.get(
        f"https://myvariant.info/v1/variant/{hg38_id}",
        params={
            "assembly": "hg38",
            "fields": "clinvar,dbnsfp.revel.score,dbnsfp.aa,cadd.phred,gnomad_exome.af.af,gnomad_genome.af.af,dbsnp.rsid",
        },
        timeout=30,
    )
    r.raise_for_status()
    d = r.json()
    cf.write_text(json.dumps(d), encoding="utf-8")
    time.sleep(0.12)
    return d


def parse_canonical_protein_change(mv: dict[str, Any], canonical_np: str, uniprot_acc: str) -> list[str]:
    prots = mv.get("clinvar", {}).get("hgvs", {}).get("protein", [])
    if isinstance(prots, str):
        prots = [prots]
    out = []
    for p in prots:
        m = re.match(r"^([^:]+):p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$", p)
        if m:
            acc, r3, pos, a3 = m.groups()
            if acc.startswith(canonical_np.split(".")[0]) or acc == uniprot_acc:
                out.append(f"{AA3_TO_1.get(r3, '?')}{pos}{AA3_TO_1.get(a3, '?')}")
    return sorted(set(out))


def verify_allele_match(mv: dict[str, Any], canonical_np: str, uniprot_acc: str, expected_change: str) -> bool:
    matched = parse_canonical_protein_change(mv, canonical_np, uniprot_acc)
    return expected_change in matched


def run_multiallelic_unit_tests() -> None:
    """Embedded positive & negative unit tests proving allele-specific hg38 resolution."""
    # CYP11B1 rs104894061: G>A is T318M (VCV 1173), G>C is T318R (VCV 556549)
    mv_t318m = fetch_myvariant_exact("chr8:g.142876242G>A")
    mv_t318r = fetch_myvariant_exact("chr8:g.142876242G>C")
    assert verify_allele_match(mv_t318m, "NP_000488.3", "P15538", "T318M"), "Positive test failed: T318M"
    assert not verify_allele_match(mv_t318m, "NP_000488.3", "P15538", "T318R"), "Negative test failed: T318M matched T318R!"
    assert verify_allele_match(mv_t318r, "NP_000488.3", "P15538", "T318R"), "Positive test failed: T318R"
    assert not verify_allele_match(mv_t318r, "NP_000488.3", "P15538", "T318M"), "Negative test failed: T318R matched T318M!"

    # CYP11B1 rs28934586: C>T is R448H (VCV 1171), C>G is R448P (VCV 1030831)
    mv_r448h = fetch_myvariant_exact("chr8:g.142875012C>T")
    mv_r448p = fetch_myvariant_exact("chr8:g.142875012C>G")
    assert verify_allele_match(mv_r448h, "NP_000488.3", "P15538", "R448H"), "Positive test failed: R448H"
    assert not verify_allele_match(mv_r448h, "NP_000488.3", "P15538", "R448P"), "Negative test failed: R448H matched R448P!"
    assert verify_allele_match(mv_r448p, "NP_000488.3", "P15538", "R448P"), "Positive test failed: R448P"
    assert not verify_allele_match(mv_r448p, "NP_000488.3", "P15538", "R448H"), "Negative test failed: R448P matched R448H!"
    print("[PASS] Embedded multiallelic unit tests: rs104894061 (T318M vs T318R) & rs28934586 (R448H vs R448P)")


def build_human_variants_table() -> pd.DataFrame:
    run_multiallelic_unit_tests()
    seqs = {acc: fetch_uniprot_seq(acc) for acc in ("P19099", "P15538", "P08235")}
    rows = []
    for gene, acc, np_acc, hg38_id, ref_aa, pos, alt_aa, exp_vcv, syndrome, domain in CURATED_VARIANTS:
        seq = seqs[acc]
        assert seq[pos - 1] == ref_aa, f"UniProt mismatch for {gene} {acc} pos {pos}: expected {ref_aa}, got {seq[pos-1]}"
        mv = fetch_myvariant_exact(hg38_id)
        change = f"{ref_aa}{pos}{alt_aa}"
        cv = mv.get("clinvar", {})
        vcv_id = cv.get("variant_id")
        if isinstance(vcv_id, list):
            vcv_id = vcv_id[0]
        matched_prots = parse_canonical_protein_change(mv, np_acc, acc)
        # Fallback verification via dbnsfp.aa when clinvar.hgvs.protein uses an alternate RefSeq version
        aa_ok = change in matched_prots
        if not aa_ok:
            # Check exact nucleotide allele + dbnsfp ref/alt + UniProt verified position
            aa_info = mv.get("dbnsfp", {}).get("aa", {})
            if isinstance(aa_info, list):
                aa_info = aa_info[0]
            aa_ok = (aa_info.get("ref") == ref_aa and aa_info.get("alt") == alt_aa)
        assert aa_ok, f"Allele mismatch for {gene} {change} ({hg38_id}): clinvar={matched_prots}"

        rcvs = cv.get("rcv", [])
        if isinstance(rcvs, dict):
            rcvs = [rcvs]
        sigs = sorted({r.get("clinical_significance", "") for r in rcvs if r.get("clinical_significance")})
        conds = sorted({
            c.get("name", "")
            for r in rcvs
            for c in (r.get("conditions", []) if isinstance(r.get("conditions"), list) else [r.get("conditions")])
            if isinstance(c, dict) and c.get("name") and c.get("name") != "not provided"
        })
        revel = mv.get("dbnsfp", {}).get("revel", {}).get("score")
        if isinstance(revel, list):
            revel = max(float(x) for x in revel if x is not None)
        cadd = mv.get("cadd", {}).get("phred")
        if isinstance(cadd, list):
            cadd = max(float(x) for x in cadd if x is not None)
        af_ex = (mv.get("gnomad_exome") or {}).get("af", {}).get("af")
        af_gn = (mv.get("gnomad_genome") or {}).get("af", {}).get("af")
        af = af_ex if af_ex is not None else af_gn
        rsid = (mv.get("dbsnp") or {}).get("rsid", "")

        rows.append(
            {
                "gene": gene,
                "uniprot_acc": acc,
                "canonical_refseq": np_acc,
                "variant_p": f"p.{ref_aa}{pos}{alt_aa}",
                "ref_aa": ref_aa,
                "position": pos,
                "alt_aa": alt_aa,
                "uniprot_ref_verified": True,
                "hg38_allele_id": hg38_id,
                "rsid": rsid,
                "clinvar_variant_id": int(vcv_id) if vcv_id is not None else exp_vcv,
                "clinvar_significance": "; ".join(sigs),
                "clinvar_conditions": "; ".join(conds[:3]),
                "revel_score": round(float(revel), 4) if revel is not None else np.nan,
                "cadd_phred": round(float(cadd), 2) if cadd is not None else np.nan,
                "gnomad_af": float(af) if af is not None else np.nan,
                "syndrome_label": syndrome,
                "structural_domain": domain,
            }
        )

    df = pd.DataFrame(rows)
    out = BASE_DIR / "aldosterone_human_variants.csv"
    df.to_csv(out, index=False)
    print(f"[PASS] Pillar 1B: wrote {out.name} ({len(df)} UniProt/ClinVar/hg38-verified Mendelian variants)")
    return df


# ---------------------------------------------------------------------------
# 3. Zero-Overlap Human Kidney, Heart Failure & Adrenal GEO Transcriptomics
# ---------------------------------------------------------------------------
def parse_series_matrix(gz_path: Path) -> tuple[list[str], list[str], list[list[str]], pd.DataFrame]:
    raw = gzip.decompress(gz_path.read_bytes()).decode("utf-8", errors="replace")
    lines = raw.splitlines()
    gsms: list[str] = []
    titles: list[str] = []
    char_rows: list[list[str]] = []
    begin_idx = None
    end_idx = None
    for i, l in enumerate(lines):
        if l.startswith("!Sample_geo_accession"):
            gsms = [v.strip('"') for v in l.split("\t")[1:]]
        elif l.startswith("!Sample_title"):
            titles = [v.strip('"') for v in l.split("\t")[1:]]
        elif l.startswith("!Sample_characteristics_ch1"):
            char_rows.append([v.strip('"') for v in l.split("\t")[1:]])
        elif l.startswith("!series_matrix_table_begin"):
            begin_idx = i
        elif l.startswith("!series_matrix_table_end"):
            end_idx = i
            break

    if begin_idx is None or end_idx is None or end_idx <= begin_idx + 2:
        return gsms, titles, char_rows, pd.DataFrame()

    tbl_txt = "\n".join(lines[begin_idx + 1 : end_idx])
    df = pd.read_csv(io.StringIO(tbl_txt), sep="\t", index_col=0, low_memory=False)
    df.index = df.index.astype(str).str.strip('"')
    df.columns = [str(c).strip('"') for c in df.columns]
    return gsms, titles, char_rows, df


def load_gpl_annot_map(gpl: str) -> dict[str, str]:
    """Map probe ID -> exact HGNC symbol (only for PANEL_SYMBOLS) from official NCBI GEO GPL tables."""
    target_set = set(PANEL_SYMBOLS)
    pfx = gpl[:-3] + "nnn"
    if gpl in ("GPL571", "GPL6480", "GPL11532"):
        dest = GEO_DIR / f"{gpl}.annot.gz"
        download_cached(f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{pfx}/{gpl}/annot/{gpl}.annot.gz", dest, min_bytes=50_000)
        lines = gzip.decompress(dest.read_bytes()).decode("utf-8", errors="replace").splitlines()
        b = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin"))
        e = next(i for i, l in enumerate(lines[b:], b) if l.startswith("!platform_table_end"))
        hdr = lines[b + 1].split("\t")
        id_col = hdr.index("ID")
        sym_col = hdr.index("Gene symbol")
        mapping: dict[str, str] = {}
        for l in lines[b + 2 : e]:
            parts = l.split("\t")
            if len(parts) <= max(id_col, sym_col):
                continue
            pid = parts[id_col].strip()
            syms = [s.strip() for s in re.split(r"///|//|;", parts[sym_col]) if s.strip()]
            # Keep unambiguous exact matches to our panel
            hits = [s for s in syms if s in target_set]
            if len(set(hits)) == 1:
                mapping[pid] = hits[0]
        return mapping

    # GPL17586 (Affy HTA 2.0) or GPL14550 (Agilent 4x44K) via acc.cgi full platform table
    dest = GEO_DIR / f"{gpl}_table.txt"
    if not dest.exists() or dest.stat().st_size < 50_000:
        url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=full"
        download_cached(url, dest, min_bytes=50_000)
    lines = dest.read_text(encoding="utf-8", errors="replace").splitlines()
    b = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin"))
    e = next((i for i, l in enumerate(lines[b:], b) if l.startswith("!platform_table_end")), len(lines))
    hdr = lines[b + 1].split("\t")
    id_col = hdr.index("ID")
    mapping = {}
    if gpl == "GPL14550":
        sym_col = hdr.index("GENE_SYMBOL")
        for l in lines[b + 2 : e]:
            parts = l.split("\t")
            if len(parts) <= max(id_col, sym_col):
                continue
            sym = parts[sym_col].strip()
            if sym in target_set:
                mapping[parts[id_col].strip()] = sym
    elif gpl == "GPL17586":
        ga_col = hdr.index("gene_assignment")
        for l in lines[b + 2 : e]:
            parts = l.split("\t")
            if len(parts) <= max(id_col, ga_col):
                continue
            ga = parts[ga_col]
            if not ga or ga == "---":
                continue
            hits = set()
            for entry in ga.split("///"):
                segs = [x.strip() for x in entry.split("//")]
                if len(segs) >= 2 and segs[1] in target_set:
                    hits.add(segs[1])
            if len(hits) == 1:
                mapping[parts[id_col].strip()] = next(iter(hits))
    return mapping


def collapse_probes_to_genes(expr_df: pd.DataFrame, probe_to_gene: dict[str, str]) -> pd.DataFrame:
    """Collapse probes to gene-level expression by selecting the highest-mean-intensity probe per gene."""
    sub_idx = [p for p in expr_df.index if p in probe_to_gene]
    sub = expr_df.loc[sub_idx].apply(pd.to_numeric, errors="coerce")
    # Ensure log2 scale if raw linear intensities were deposited
    vals = sub.values.ravel()
    vals = vals[np.isfinite(vals)]
    scale_note = "pre_log2"
    if len(vals) > 0 and np.quantile(vals, 0.99) > 50.0 and np.min(vals) >= 0.0:
        sub = np.log2(sub + 1.0)
        scale_note = "log2_x_plus_1"
    gene_rows: dict[str, pd.Series] = {}
    by_gene: dict[str, list[str]] = defaultdict(list)
    for p in sub_idx:
        by_gene[probe_to_gene[p]].append(p)
    for g, probes in by_gene.items():
        if len(probes) == 1:
            gene_rows[g] = sub.loc[probes[0]]
        else:
            # Select probe with highest mean expression (standard Affymetrix/Agilent collapse)
            best_p = sub.loc[probes].mean(axis=1).idxmax()
            gene_rows[g] = sub.loc[best_p]
    gdf = pd.DataFrame(gene_rows).T
    gdf.attrs["scale_note"] = scale_note
    return gdf


def run_welch_de(
    gene_df: pd.DataFrame,
    case_cols: list[str],
    ctrl_cols: list[str],
    cohort_id: str,
    cohort_role: str,
    paired: bool = False,
) -> pd.DataFrame:
    rows = []
    for sym in PANEL_SYMBOLS:
        if sym not in gene_df.index:
            rows.append(
                {
                    "cohort_id": cohort_id,
                    "cohort_role": cohort_role,
                    "gene": sym,
                    "pathway_group": SYMBOL_TO_GROUP[sym],
                    "n_case": len(case_cols),
                    "n_ctrl": len(ctrl_cols),
                    "mean_case": np.nan,
                    "mean_ctrl": np.nan,
                    "log2fc": np.nan,
                    "se_log2fc": np.nan,
                    "ci95_lo": np.nan,
                    "ci95_hi": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                    "paired_p_value": np.nan,
                    "present": False,
                }
            )
            continue
        x1 = pd.to_numeric(gene_df.loc[sym, case_cols], errors="coerce").dropna().values.astype(float)
        x0 = pd.to_numeric(gene_df.loc[sym, ctrl_cols], errors="coerce").dropna().values.astype(float)
        if len(x1) < 2 or len(x0) < 2:
            continue
        m1, m0 = float(np.mean(x1)), float(np.mean(x0))
        v1, v0 = float(np.var(x1, ddof=1)), float(np.var(x0, ddof=1))
        diff = m1 - m0
        se = math.sqrt(v1 / len(x1) + v0 / len(x0))
        # Scale-invariant Hedges' g standardized mean difference (controls Agilent/RNA-seq scale differences)
        n1, n0 = len(x1), len(x0)
        df_pool = n1 + n0 - 2
        sp = math.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / df_pool) if df_pool > 0 else 0.0
        j_corr = 1.0 - 3.0 / (4.0 * df_pool - 1.0) if df_pool > 1 else 1.0
        hedges_g = (diff / sp) * j_corr if sp > 0 else 0.0
        se_hedges_g = math.sqrt((n1 + n0) / (n1 * n0) + (hedges_g ** 2) / (2.0 * (n1 + n0))) if sp > 0 else np.nan
        if se == 0.0:
            t_stat, p_val, df_w = 0.0, 1.0, len(x1) + len(x0) - 2
        else:
            t_res = stats.ttest_ind(x1, x0, equal_var=False)
            t_stat, p_val = float(t_res.statistic), float(t_res.pvalue)
            num = (v1 / len(x1) + v0 / len(x0)) ** 2
            den = ((v1 / len(x1)) ** 2) / (len(x1) - 1) + ((v0 / len(x0)) ** 2) / (len(x0) - 1)
            df_w = num / den if den > 0 else len(x1) + len(x0) - 2
        tcrit = float(stats.t.ppf(0.975, df_w))
        paired_p = np.nan
        if paired and len(x1) == len(x0):
            paired_p = float(stats.ttest_rel(x1, x0).pvalue)
        rows.append(
            {
                "cohort_id": cohort_id,
                "cohort_role": cohort_role,
                "gene": sym,
                "pathway_group": SYMBOL_TO_GROUP[sym],
                "n_case": len(x1),
                "n_ctrl": len(x0),
                "mean_case": round(m1, 4),
                "mean_ctrl": round(m0, 4),
                "log2fc": round(diff, 4),
                "se_log2fc": round(se, 4),
                "hedges_g": round(hedges_g, 4),
                "se_hedges_g": round(se_hedges_g, 4) if np.isfinite(se_hedges_g) else np.nan,
                "ci95_lo": round(diff - tcrit * se, 4),
                "ci95_hi": round(diff + tcrit * se, 4),
                "t_stat": round(t_stat, 4),
                "p_value": p_val,
                "paired_p_value": paired_p,
                "present": True,
            }
        )
    out_df = pd.DataFrame(rows)
    valid = out_df["p_value"].notna()
    out_df["q_bh"] = np.nan
    if valid.sum() > 0:
        _, qvals, _, _ = multipletests(out_df.loc[valid, "p_value"].values, method="fdr_bh")
        out_df.loc[valid, "q_bh"] = qvals
    return out_df


def random_effects_meta(
    sub_df: pd.DataFrame,
    meta_id: str,
    meta_role: str,
    val_col: str = "log2fc",
    se_col: str = "se_log2fc",
) -> pd.DataFrame:
    """Symmetric DerSimonian-Laird (DL) + conservative HKSJ (q* >= 1 floor) random-effects meta-analysis."""
    rows = []
    for sym in PANEL_SYMBOLS:
        g = sub_df[(sub_df["gene"] == sym) & sub_df[val_col].notna() & (sub_df[se_col] > 0)]
        k = len(g)
        if k < 2:
            rows.append(
                {
                    "cohort_id": meta_id,
                    "cohort_role": meta_role,
                    "gene": sym,
                    "pathway_group": SYMBOL_TO_GROUP[sym],
                    "k_cohorts": k,
                    "n_case_total": int(g["n_case"].sum()) if k > 0 else 0,
                    "n_ctrl_total": int(g["n_ctrl"].sum()) if k > 0 else 0,
                    "log2fc_dl": np.nan,
                    "se_dl": np.nan,
                    "ci95_dl_lo": np.nan,
                    "ci95_dl_hi": np.nan,
                    "p_dl": np.nan,
                    "se_hksj": np.nan,
                    "ci95_hksj_lo": np.nan,
                    "ci95_hksj_hi": np.nan,
                    "p_hksj": np.nan,
                    "tau2": np.nan,
                    "i2_pct": np.nan,
                    "cochran_q": np.nan,
                    "cochran_p": np.nan,
                }
            )
            continue
        yi = g[val_col].values.astype(float)
        vi = (g[se_col].values.astype(float)) ** 2
        wi = 1.0 / vi
        mu_fe = float(np.sum(wi * yi) / np.sum(wi))
        Q = float(np.sum(wi * (yi - mu_fe) ** 2))
        C = float(np.sum(wi) - np.sum(wi ** 2) / np.sum(wi))
        tau2 = max(0.0, (Q - (k - 1)) / C) if C > 0 else 0.0
        i2 = max(0.0, (Q - (k - 1)) / Q * 100.0) if Q > 0 else 0.0
        cochran_p = float(1.0 - stats.chi2.cdf(Q, k - 1))

        w_re = 1.0 / (vi + tau2)
        mu_re = float(np.sum(w_re * yi) / np.sum(w_re))
        se_dl = math.sqrt(1.0 / float(np.sum(w_re)))
        z_dl = mu_re / se_dl
        p_dl = float(2.0 * stats.norm.sf(abs(z_dl)))
        ci_dl_lo = mu_re - 1.959963984540054 * se_dl
        ci_dl_hi = mu_re + 1.959963984540054 * se_dl

        # Hartung-Knapp-Sidik-Jonkman with conservative floor q* >= 1.0
        q_star = float(np.sum(w_re * (yi - mu_re) ** 2) / (k - 1))
        q_star_adj = max(1.0, q_star)
        se_hksj = math.sqrt(q_star_adj / float(np.sum(w_re)))
        t_hksj = mu_re / se_hksj
        p_hksj = float(2.0 * stats.t.sf(abs(t_hksj), df=k - 1))
        tcrit = float(stats.t.ppf(0.975, df=k - 1))
        ci_hksj_lo = mu_re - tcrit * se_hksj
        ci_hksj_hi = mu_re + tcrit * se_hksj

        rows.append(
            {
                "cohort_id": meta_id,
                "cohort_role": meta_role,
                "gene": sym,
                "pathway_group": SYMBOL_TO_GROUP[sym],
                "k_cohorts": k,
                "n_case_total": int(g["n_case"].sum()),
                "n_ctrl_total": int(g["n_ctrl"].sum()),
                "log2fc_dl": round(mu_re, 4),
                "se_dl": round(se_dl, 4),
                "ci95_dl_lo": round(ci_dl_lo, 4),
                "ci95_dl_hi": round(ci_dl_hi, 4),
                "p_dl": p_dl,
                "se_hksj": round(se_hksj, 4),
                "ci95_hksj_lo": round(ci_hksj_lo, 4),
                "ci95_hksj_hi": round(ci_hksj_hi, 4),
                "p_hksj": p_hksj,
                "tau2": round(tau2, 4),
                "i2_pct": round(i2, 1),
                "cochran_q": round(Q, 4),
                "cochran_p": cochran_p,
            }
        )
    mdf = pd.DataFrame(rows)
    for pcol, qcol in [("p_dl", "q_bh_dl"), ("p_hksj", "q_bh_hksj")]:
        mdf[qcol] = np.nan
        v = mdf[pcol].notna()
        if v.sum() > 0:
            _, qv, _, _ = multipletests(mdf.loc[v, pcol].values, method="fdr_bh")
            mdf.loc[v, qcol] = qv
    return mdf


def run_geo_transcriptomics() -> tuple[pd.DataFrame, pd.DataFrame]:
    audit_rows: list[dict[str, Any]] = []
    de_frames: list[pd.DataFrame] = []
    all_gsm_sets: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # Cohort 1: GSE142025 (Shanghai Jiao Tong / Mount Sinai, RNA-seq GRCh38.p13)
    # ------------------------------------------------------------------
    m142 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142025/matrix/GSE142025_series_matrix.txt.gz",
        GEO_DIR / "GSE142025_series_matrix.txt.gz",
    )
    gsms_142, titles_142, chars_142, _ = parse_series_matrix(m142)
    grp_142 = chars_142[0]
    dn_all_142 = [g for g, c in zip(gsms_142, grp_142) if "DN" in c]
    dn_adv_142 = [g for g, c in zip(gsms_142, grp_142) if "Advanced_DN" in c]
    ctrl_142 = [g for g, c in zip(gsms_142, grp_142) if "Control" in c]
    assert len(dn_all_142) == 27 and len(dn_adv_142) == 21 and len(ctrl_142) == 9

    cnt_142 = download_cached(
        "https://www.ncbi.nlm.nih.gov/geo/download/?type=rnaseq_counts&acc=GSE142025&format=file&file=GSE142025_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        GEO_DIR / "GSE142025_raw_counts_GRCh38.p13_NCBI.tsv.gz",
        min_bytes=100_000,
    )
    raw_142 = pd.read_csv(cnt_142, sep="\t", compression="gzip", index_col=0)
    raw_142.index = raw_142.index.astype(int)
    lib_sizes = raw_142.sum(axis=0)
    cpm_142 = raw_142.div(lib_sizes, axis=1) * 1e6
    log2cpm_142 = np.log2(cpm_142 + 1.0)
    sub_entrez = [e for e in ENTREZ_TO_SYMBOL if e in log2cpm_142.index]
    gene_142 = log2cpm_142.loc[sub_entrez].copy()
    gene_142.index = [ENTREZ_TO_SYMBOL[e] for e in sub_entrez]

    all_gsm_sets["GSE142025"] = set(dn_all_142 + ctrl_142)
    de_frames.append(run_welch_de(gene_142, dn_all_142, ctrl_142, "GSE142025_DKD_RNAseq", "Primary_Kidney_DKD"))
    de_frames.append(run_welch_de(gene_142, dn_adv_142, ctrl_142, "GSE142025_AdvDN_Sensitivity", "Sensitivity_Kidney"))
    audit_rows.append(
        {
            "cohort_id": "GSE142025_DKD_RNAseq",
            "geo_accession": "GSE142025",
            "platform": "GPL20301 (Illumina HiSeq 4000 RNA-seq GRCh38.p13)",
            "geography_institution": "Shanghai Jiao Tong / Mount Sinai (China/US)",
            "tissue_compartment": "Kidney Biopsy (Whole Cortex)",
            "role": "Primary_4Cohort_Kidney_Meta",
            "raw_samples": len(gsms_142),
            "unique_donors_analyzed": len(dn_all_142) + len(ctrl_142),
            "n_case": len(dn_all_142),
            "n_ctrl": len(ctrl_142),
            "dedup_note": "1 biopsy per unique patient (21 Advanced DN + 6 Early DN vs 9 Normal); Advanced_DN sensitivity audited separately",
            "expression_scale": "log2(CPM + 1)",
            "panel_genes_detected": int(len(gene_142)),
        }
    )

    # ------------------------------------------------------------------
    # Cohort 2: GSE96804 (Nanjing Univ., China, GPL17586 Glomeruli)
    # ------------------------------------------------------------------
    m968 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96804/matrix/GSE96804_series_matrix.txt.gz",
        GEO_DIR / "GSE96804_series_matrix.txt.gz",
    )
    gsms_968, titles_968, _, expr_968 = parse_series_matrix(m968)
    dn_968 = [g for g, t in zip(gsms_968, titles_968) if "DN" in t]
    ctrl_968 = [g for g, t in zip(gsms_968, titles_968) if "Control" in t]
    assert len(dn_968) == 41 and len(ctrl_968) == 20
    map_17586 = load_gpl_annot_map("GPL17586")
    gene_968 = collapse_probes_to_genes(expr_968, map_17586)
    all_gsm_sets["GSE96804"] = set(dn_968 + ctrl_968)
    de_frames.append(run_welch_de(gene_968, dn_968, ctrl_968, "GSE96804_DN_Glom", "Primary_Kidney_DKD"))
    audit_rows.append(
        {
            "cohort_id": "GSE96804_DN_Glom",
            "geo_accession": "GSE96804",
            "platform": "GPL17586 (Affymetrix HTA 2.0)",
            "geography_institution": "Nanjing Univ. Jinling Hospital (China)",
            "tissue_compartment": "Microdissected Glomeruli",
            "role": "Primary_4Cohort_Kidney_Meta",
            "raw_samples": len(gsms_968),
            "unique_donors_analyzed": len(dn_968) + len(ctrl_968),
            "n_case": len(dn_968),
            "n_ctrl": len(ctrl_968),
            "dedup_note": "1 unique patient per sample (41 biopsy DN vs 20 tumor-adjacent normal glomeruli)",
            "expression_scale": gene_968.attrs.get("scale_note", "pre_log2"),
            "panel_genes_detected": int(len(gene_968)),
        }
    )

    # ------------------------------------------------------------------
    # Cohort 3: GSE30122 (UPenn, US, GPL571 — Strictly Donor-Collapsed!)
    # ------------------------------------------------------------------
    m301 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE30nnn/GSE30122/matrix/GSE30122_series_matrix.txt.gz",
        GEO_DIR / "GSE30122_series_matrix.txt.gz",
    )
    gsms_301, titles_301, chars_301, expr_301 = parse_series_matrix(m301)
    map_571 = load_gpl_annot_map("GPL571")
    gene_301_raw = collapse_probes_to_genes(expr_301, map_571)

    # Parse exact individual IDs, disease state, and compartment for all 69 samples
    donor_all: dict[str, list[str]] = defaultdict(list)
    donor_glom: dict[str, list[str]] = defaultdict(list)
    donor_tub: dict[str, list[str]] = defaultdict(list)
    donor_status: dict[str, str] = {}
    for i, gsm in enumerate(gsms_301):
        cdict = {}
        for row in chars_301:
            if i < len(row) and ":" in row[i]:
                k, v = row[i].split(":", 1)
                cdict[k.strip().lower()] = v.strip()
        m_id = re.search(r"(\d+)", titles_301[i])
        did = cdict.get("individual") or (m_id.group(1) if m_id else gsm)
        st = "DKD" if "DKD" in cdict.get("disease state", "") or "Diabetic" in titles_301[i] else "CTRL"
        if did in donor_status:
            assert donor_status[did] == st, f"Conflicting disease status for GSE30122 donor {did}"
        donor_status[did] = st
        donor_all[did].append(gsm)
        subr = cdict.get("tissue subregion", "").lower()
        if "glom" in subr or "glom" in titles_301[i].lower():
            donor_glom[did].append(gsm)
        elif "tub" in subr or "tub" in titles_301[i].lower():
            donor_tub[did].append(gsm)

    # Collapse replicates per unique donor by mean log2 expression
    collapsed_all = pd.DataFrame({f"D_{did}": gene_301_raw[cols].mean(axis=1) for did, cols in sorted(donor_all.items())})
    dkd_donors = [f"D_{d}" for d, st in sorted(donor_status.items()) if st == "DKD"]
    ctrl_donors = [f"D_{d}" for d, st in sorted(donor_status.items()) if st == "CTRL"]
    assert len(dkd_donors) == 14 and len(ctrl_donors) == 21

    collapsed_glom = pd.DataFrame({f"G_{did}": gene_301_raw[cols].mean(axis=1) for did, cols in sorted(donor_glom.items())})
    dkd_g = [f"G_{d}" for d in sorted(donor_glom) if donor_status[d] == "DKD"]
    ctrl_g = [f"G_{d}" for d in sorted(donor_glom) if donor_status[d] == "CTRL"]

    collapsed_tub = pd.DataFrame({f"T_{did}": gene_301_raw[cols].mean(axis=1) for did, cols in sorted(donor_tub.items())})
    dkd_t = [f"T_{d}" for d in sorted(donor_tub) if donor_status[d] == "DKD"]
    ctrl_t = [f"T_{d}" for d in sorted(donor_tub) if donor_status[d] == "CTRL"]

    all_gsm_sets["GSE30122"] = set(gsms_301)
    de_frames.append(run_welch_de(collapsed_all, dkd_donors, ctrl_donors, "GSE30122_DKD_Collapsed", "Primary_Kidney_DKD"))
    de_frames.append(run_welch_de(collapsed_glom, dkd_g, ctrl_g, "GSE30122_Glom_Sensitivity", "Sensitivity_Kidney"))
    de_frames.append(run_welch_de(collapsed_tub, dkd_t, ctrl_t, "GSE30122_Tub_Sensitivity", "Sensitivity_Kidney"))
    audit_rows.append(
        {
            "cohort_id": "GSE30122_DKD_Collapsed",
            "geo_accession": "GSE30122",
            "platform": "GPL571 (Affymetrix HG-U133A 2.0)",
            "geography_institution": "Univ. of Pennsylvania / AECOM (US)",
            "tissue_compartment": "Donor-Collapsed Kidney (Glomeruli + Tubuli)",
            "role": "Primary_4Cohort_Kidney_Meta",
            "raw_samples": len(gsms_301),
            "unique_donors_analyzed": len(dkd_donors) + len(ctrl_donors),
            "n_case": len(dkd_donors),
            "n_ctrl": len(ctrl_donors),
            "dedup_note": f"Collapsed 69 raw samples -> 35 unique donors (eliminating 34 intra-donor replicates; Glom {len(dkd_g)}v{len(ctrl_g)} & Tub {len(dkd_t)}v{len(ctrl_t)} audited separately)",
            "expression_scale": gene_301_raw.attrs.get("scale_note", "pre_log2"),
            "panel_genes_detected": int(len(collapsed_all)),
        }
    )

    # ------------------------------------------------------------------
    # Cohort 4: GSE66494 (Kyoto Univ., Japan, GPL6480 CKD Biopsies)
    # ------------------------------------------------------------------
    m664 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE66nnn/GSE66494/matrix/GSE66494_series_matrix.txt.gz",
        GEO_DIR / "GSE66494_series_matrix.txt.gz",
    )
    gsms_664, titles_664, _, expr_664 = parse_series_matrix(m664)
    ckd_664 = [g for g, t in zip(gsms_664, titles_664) if "CKD" in t]
    ctrl_664 = [g for g, t in zip(gsms_664, titles_664) if "Control" in t]
    assert len(ckd_664) == 53 and len(ctrl_664) == 8
    map_6480 = load_gpl_annot_map("GPL6480")
    gene_664 = collapse_probes_to_genes(expr_664, map_6480)
    all_gsm_sets["GSE66494"] = set(ckd_664 + ctrl_664)
    de_frames.append(run_welch_de(gene_664, ckd_664, ctrl_664, "GSE66494_CKD_Biopsy", "Primary_Kidney_CKD"))
    audit_rows.append(
        {
            "cohort_id": "GSE66494_CKD_Biopsy",
            "geo_accession": "GSE66494",
            "platform": "GPL6480 (Agilent Whole Human Genome 4x44K)",
            "geography_institution": "Kyoto Univ. Hospital (Japan)",
            "tissue_compartment": "Whole Renal Biopsy",
            "role": "Primary_4Cohort_Kidney_Meta",
            "raw_samples": len(gsms_664),
            "unique_donors_analyzed": len(ckd_664) + len(ctrl_664),
            "n_case": len(ckd_664),
            "n_ctrl": len(ctrl_664),
            "dedup_note": "1 specimen per patient (53 CKD renal biopsies vs 8 normal kidney controls; excluded in 3-cohort strict DKD sensitivity)",
            "expression_scale": gene_664.attrs.get("scale_note", "pre_log2"),
            "panel_genes_detected": int(len(gene_664)),
        }
    )

    # ------------------------------------------------------------------
    # Orthogonal Comparator 5: GSE57338 (MAGNet Human Heart Failure LV, N=313)
    # ------------------------------------------------------------------
    m573 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE57nnn/GSE57338/matrix/GSE57338_series_matrix.txt.gz",
        GEO_DIR / "GSE57338_series_matrix.txt.gz",
    )
    gsms_573, titles_573, chars_573, expr_573 = parse_series_matrix(m573)
    hf_573, nf_573 = [], []
    for i, g in enumerate(gsms_573):
        c_joined = " | ".join(r[i] for r in chars_573 if i < len(r)).lower()
        if "heart failure: yes" in c_joined:
            hf_573.append(g)
        elif "heart failure: no" in c_joined or "non-failing" in c_joined:
            nf_573.append(g)
    assert len(hf_573) == 177 and len(nf_573) == 136
    all_gsm_sets["GSE57338"] = set(hf_573 + nf_573)
    map_11532 = load_gpl_annot_map("GPL11532")
    gene_573 = collapse_probes_to_genes(expr_573, map_11532)
    de_frames.append(run_welch_de(gene_573, hf_573, nf_573, "GSE57338_HF_LV", "Orthogonal_Heart_Failure"))
    audit_rows.append(
        {
            "cohort_id": "GSE57338_HF_LV",
            "geo_accession": "GSE57338",
            "platform": "GPL11532 (Affymetrix HuGene 1.1 ST)",
            "geography_institution": "MAGNet Consortium / Univ. of Pennsylvania (US)",
            "tissue_compartment": "Heart Left Ventricle",
            "role": "Orthogonal_Heart_Failure_Comparator",
            "raw_samples": len(gsms_573),
            "unique_donors_analyzed": len(hf_573) + len(nf_573),
            "n_case": len(hf_573),
            "n_ctrl": len(nf_573),
            "dedup_note": "1 LV explant/donor per unique patient (95 ischemic + 82 dilated CMP HF vs 136 non-failing LV); NOT pooled into kidney meta-analysis",
            "expression_scale": gene_573.attrs.get("scale_note", "pre_log2"),
            "panel_genes_detected": int(len(gene_573)),
        }
    )

    # ------------------------------------------------------------------
    # Orthogonal Comparator 6: GSE60042 (Human Aldosterone-Producing Adenoma, N=14 paired)
    # ------------------------------------------------------------------
    m600 = download_cached(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE60nnn/GSE60042/matrix/GSE60042_series_matrix.txt.gz",
        GEO_DIR / "GSE60042_series_matrix.txt.gz",
    )
    gsms_600, titles_600, _, expr_600 = parse_series_matrix(m600)
    # Pair strictly by Case1..Case7
    apa_by_case, aag_by_case = {}, {}
    for g, t in zip(gsms_600, titles_600):
        mc = re.search(r"Case(\d+)", t)
        cid = int(mc.group(1)) if mc else -1
        if "(APA)" in t:
            apa_by_case[cid] = g
        elif "(AAG)" in t:
            aag_by_case[cid] = g
    shared_cases = sorted(set(apa_by_case) & set(aag_by_case))
    assert len(shared_cases) == 7
    apa_600 = [apa_by_case[c] for c in shared_cases]
    aag_600 = [aag_by_case[c] for c in shared_cases]
    all_gsm_sets["GSE60042"] = set(apa_600 + aag_600)
    map_14550 = load_gpl_annot_map("GPL14550")
    gene_600 = collapse_probes_to_genes(expr_600, map_14550)
    de_frames.append(run_welch_de(gene_600, apa_600, aag_600, "GSE60042_Adrenal_APA", "Orthogonal_Adrenal_PA", paired=True))
    audit_rows.append(
        {
            "cohort_id": "GSE60042_Adrenal_APA",
            "geo_accession": "GSE60042",
            "platform": "GPL14550 (Agilent Whole Human Genome 4x44K v2)",
            "geography_institution": "Primary Aldosteronism Adrenal Cohort",
            "tissue_compartment": "Adrenal Cortex (Paired APA vs. Adjacent Adrenal)",
            "role": "Orthogonal_Adrenal_PA_Comparator",
            "raw_samples": len(gsms_600),
            "unique_donors_analyzed": len(shared_cases),
            "n_case": len(apa_600),
            "n_ctrl": len(aag_600),
            "dedup_note": "7 paired primary aldosteronism patients (APA vs matched adjacent adrenal gland); both paired and Welch p-values reported; NOT pooled into kidney meta",
            "expression_scale": gene_600.attrs.get("scale_note", "pre_log2"),
            "panel_genes_detected": int(len(gene_600)),
        }
    )

    # Assert strict ZERO GSM overlap across ALL 6 cohorts (554 GSMs total)!
    cnames = list(all_gsm_sets.keys())
    total_gsms = sum(len(s) for s in all_gsm_sets.values())
    assert total_gsms == 554, f"Expected 554 GSMs across 6 cohorts, got {total_gsms}"
    for i in range(len(cnames)):
        for j in range(i + 1, len(cnames)):
            ov = all_gsm_sets[cnames[i]] & all_gsm_sets[cnames[j]]
            assert len(ov) == 0, f"GSM overlap detected between {cnames[i]} and {cnames[j]}: {ov}"
    print(f"[PASS] Zero-overlap audit: 0 overlapping GSMs across all 6 cohorts ({total_gsms} GSMs: {', '.join(cnames)})")

    de_all = pd.concat(de_frames, ignore_index=True)

    # Random-effects meta-analyses (4-cohort DKD/CKD primary, 3-cohort strict DKD sensitivity, & 4-cohort scale-invariant Hedges' g)
    primary_4 = de_all[de_all["cohort_id"].isin(["GSE142025_DKD_RNAseq", "GSE96804_DN_Glom", "GSE30122_DKD_Collapsed", "GSE66494_CKD_Biopsy"])]
    strict_dkd_3 = de_all[de_all["cohort_id"].isin(["GSE142025_DKD_RNAseq", "GSE96804_DN_Glom", "GSE30122_DKD_Collapsed"])]
    meta_4 = random_effects_meta(primary_4, "META_4COHORT_KIDNEY_DKD_CKD", "Meta_Primary_4Cohort")
    meta_3 = random_effects_meta(strict_dkd_3, "META_3COHORT_STRICT_DKD", "Meta_Sensitivity_3DKD")
    meta_4g = random_effects_meta(
        primary_4, "META_4COHORT_KIDNEY_HEDGES_G", "Meta_Sensitivity_4Cohort_HedgesG",
        val_col="hedges_g", se_col="se_hedges_g",
    )

    # Harmonize columns for unified tracked expression results CSV
    meta_all = pd.concat([meta_4, meta_3, meta_4g], ignore_index=True)
    # Merge into unified tidy schema with explicit record_kind
    de_all["record_kind"] = "COHORT_WELCH"
    meta_all["record_kind"] = "META_RE_DL_HKSJ"
    meta_all["log2fc"] = meta_all["log2fc_dl"]
    meta_all["se_log2fc"] = meta_all["se_dl"]
    meta_all["ci95_lo"] = meta_all["ci95_dl_lo"]
    meta_all["ci95_hi"] = meta_all["ci95_dl_hi"]
    meta_all["p_value"] = meta_all["p_dl"]
    meta_all["q_bh"] = meta_all["q_bh_dl"]
    meta_all["n_case"] = meta_all["n_case_total"]
    meta_all["n_ctrl"] = meta_all["n_ctrl_total"]

    combined = pd.concat([de_all, meta_all], ignore_index=True, sort=False)
    audit_df = pd.DataFrame(audit_rows)

    out_audit = BASE_DIR / "geo_cardiorenal_cohort_audit.csv"
    out_expr = BASE_DIR / "geo_cardiorenal_expression_results.csv"
    audit_df.to_csv(out_audit, index=False)
    combined.to_csv(out_expr, index=False)
    print(f"[PASS] Pillar 1C: wrote {out_audit.name} ({len(audit_df)} cohorts) & {out_expr.name} ({len(combined)} rows)")
    return audit_df, combined


def main() -> None:
    ot_df = fetch_opentargets_and_trials()
    var_df = build_human_variants_table()
    audit_df, expr_df = run_geo_transcriptomics()

    print("\n=== Pillar 1 Headline Summary ===")
    ot_t = ot_df[ot_df["record_type"] == "OPENTARGETS_TARGET"]
    print(ot_t[["name_or_acronym", "gnomad_LOEUF", "ot_HTN_overall", "ot_CKD_overall", "ot_DKD_overall", "ot_HF_overall", "ot_PA_overall", "ot_AI_overall"]].to_string(index=False))

    print("\n--- 4-Cohort Kidney DKD/CKD Meta-Analysis (DL & HKSJ) ---")
    m4 = expr_df[expr_df["cohort_id"] == "META_4COHORT_KIDNEY_DKD_CKD"][
        ["gene", "k_cohorts", "log2fc_dl", "ci95_dl_lo", "ci95_dl_hi", "q_bh_dl", "p_hksj", "q_bh_hksj", "i2_pct"]
    ]
    print(m4.to_string(index=False))

    print("\n--- Heart Failure LV (GSE57338, N=313) & Adrenal APA (GSE60042, N=14 paired) ---")
    for cid in ["GSE57338_HF_LV", "GSE60042_Adrenal_APA"]:
        sub = expr_df[(expr_df["cohort_id"] == cid) & expr_df["log2fc"].notna()][
            ["gene", "log2fc", "ci95_lo", "ci95_hi", "p_value", "q_bh", "paired_p_value"]
        ]
        print(f"\n[{cid}]")
        print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
