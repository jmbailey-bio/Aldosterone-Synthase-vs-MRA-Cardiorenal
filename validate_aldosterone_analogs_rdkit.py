"""Pillar 4: RCSB CCD 3D-Stereo Verification, FDA-Approved Baxdrostat & Finerenone
Stereochemical Authentication (with Enantiomer-Rejection Unit Tests), and Rigid-9GC7 /
Rigid-6XZ9 3D Clearance-Screened Cardiorenal Analog Design.

Executes:
1. Direct reconstruction of seven crystallized ligands from RCSB CCD CIF bond graphs
   paired with experimental 3D heavy-atom crystal coordinates (9GC7 A1IJ6, 5MWP ECV,
   6L88 E6R, 5MWY YNU, 2AB2 SNL, 6XZ9 O4W, 7M8V YSY), verifying 100% 3D stereo and
   chiral graph isomorphism against official RCSB CCD canonical isomeric SMILES while
   explicitly documenting the deposited A1IJ6 OpenEye cumulene artifact (C14H14N4O2,
   MW 270.29, InChIKey BZGASCWVHGFRKP-QMMMGPOBSA-N) vs. true benzenoid (C14H16N4O2,
   MW 272.31, InChIKey FGDXSTJSFGCWEJ-QMMMGPOBSA-N).
2. Live verification of FDA-approved baxdrostat (BAXFENDY, NDA219878, approved May 15,
   2026, (8R), C22H25N3O2) and finerenone (KERENDIA, NDA215341, (4S), C21H22N4O3)
   against PubChem REST and 2026 DailyMed SPL Section 11, with embedded IUPAC-2013 CIP
   enantiomer-rejection unit tests confirming (8S)-baxdrostat, (4R)-finerenone, and
   (2R)-A1IJ6 are strictly rejected.
3. Core-pinned 3D constrained ETKDGv3 + MMFF94s design and rigid-crystal clearance screening
   of 6 clash-free, stereochemically verified cardiorenal analogs plus 4 rejected steric probes:
   - Series A (NR3C2-OPT-1..3): cavity-resculpting edits inside the 100%-buried closed-H12
     Feb 18, 2026 1.46 A 9GC7 A1IJ6 cavity, preserving the buried (2S)-acylurea + benzonitrile
     (Gln776/Arg817/Asn770/Thr945) pharmacophore intact while maintaining intracellular
     nuclear-receptor permeability (cLogP 1.49-1.82, TPSA 108.01 A^2, QED 0.777-0.786,
     core RMSD <= 0.15 A, rigid-9GC7 modified-atom min 3D clearance >= 3.00 A). Also logs
     4 rejected steric probes (cyclobutyl, oxetanyl, cyclopentyl, tert-butyl; < 3.00 A).
   - Series B (CYP11B2-OPT-4..6): solvent-facing channel-exit heterocyclic bioisosteres on
     2.77 A 6XZ9 O4W (3-pyridyl isoindolin-1-one core pinned; O26 35.5%, C32 11.6%, C31 10.3%
     exposed in pdb_aldosterone_atom_sasa.csv), programmatically asserting preservation of BOTH
     the CYP11B2-divergent first-shell Gln404.OE1/NE2 contact (<= 4.15 A) AND the Tyr485.OH
     H-bond acceptor interaction (<= 3.25 A), core RMSD <= 0.15 A, rigid-6XZ9 modified-atom
     clearance >= 3.00 A, lower cLogP than O4W (2.50-2.96 vs 3.27), and PAINS/Brenk/Ro5 = 0.
   All designed candidates are strictly in-silico hypotheses requiring synthesis and assay validation.

Tracked CSV output:
- aldosterone_analog_candidates.csv
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB.MMCIFParser import MMCIFParser
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog, QED, rdCIPLabeler, rdMolDescriptors

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
CCD_DIR = CACHE_DIR / "ccd"
DM_DIR = CACHE_DIR / "dailymed"
CCD_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AldosteroneAnalogValidator/1.0 (academic)"})

# Filter catalogs (PAINS + Brenk)
_p_pains = FilterCatalog.FilterCatalogParams()
_p_pains.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
CAT_PAINS = FilterCatalog.FilterCatalog(_p_pains)

_p_brenk = FilterCatalog.FilterCatalogParams()
_p_brenk.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
CAT_BRENK = FilterCatalog.FilterCatalog(_p_brenk)

CCD_BENCHMARKS: list[tuple[str, str, str, str]] = [
    ("9GC7", "A1IJ6", "NR3C2_Ref_2026_Acylurea", "NR3C2 (1.46 A, Feb 2026; S810L passive antagonist)"),
    ("5MWP", "ECV", "NR3C2_Ref_Balcinrenone", "NR3C2 (1.82 A, AZD9977)"),
    ("6L88", "E6R", "NR3C2_Ref_Esaxerenone", "NR3C2 (3.00 A, H12 Displ.)"),
    ("5MWY", "YNU", "NR3C2_Ref_Eplerenone", "NR3C2 (1.75 A, Steroidal MRA)"),
    ("2AB2", "SNL", "NR3C2_Ref_Spironolactone", "NR3C2 (1.85 A, S810L Mutant)"),
    ("6XZ9", "O4W", "CYP11B2_Ref_Selective_O4W", "CYP11B2 (2.77 A, 3-Pyridyl Isoindolin-1-one)"),
    ("7M8V", "YSY", "CYP11B2_Ref_Osilodrostat", "CYP11B2 (3.08 A, Dual CYP11B1/B2)"),
]


def download_ccd(ccd_id: str) -> Path:
    dest = CCD_DIR / f"{ccd_id}.cif"
    if not dest.exists() or dest.stat().st_size < 500:
        r = SESSION.get(f"https://files.rcsb.org/ligands/download/{ccd_id}.cif", timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        time.sleep(0.15)
    return dest


def parse_ccd_canonical_smiles(ccd_path: Path) -> str:
    txt = ccd_path.read_text(encoding="utf-8", errors="replace")
    # Prefer CACTVS SMILES_CANONICAL (bypasses OpenEye cumulene artifact in A1IJ6.cif)
    cands = []
    for line in txt.splitlines():
        if "SMILES_CANONICAL" in line:
            quoted = re.findall(r'"([^"]+)"', line)
            smi = quoted[-1] if quoted else line.split()[-1]
            if smi and "=C=C=" not in smi and Chem.MolFromSmiles(smi) is not None:
                cands.append((0 if "CACTVS" in line else 1, smi))
    cands.sort()
    assert cands, f"No valid SMILES_CANONICAL found in {ccd_path.name}"
    return cands[0][1]


def audit_a1ij6_ccd_cumulene_artifact(ccd_path: Path, true_mol: Chem.Mol) -> None:
    """Verify the RCSB A1IJ6 CCD OpenEye cumulene deposition artifact vs. true benzenoid."""
    txt = ccd_path.read_text(encoding="utf-8", errors="replace")
    assert "BZGASCWVHGFRKP-QMMMGPOBSA-N" in txt, "Expected deposited A1IJ6 cumulene InChIKey in CCD CIF"
    true_ik = Chem.MolToInchiKey(true_mol)
    assert true_ik == "FGDXSTJSFGCWEJ-QMMMGPOBSA-N", f"Unexpected true A1IJ6 benzenoid InChIKey: {true_ik}"
    assert rdMolDescriptors.CalcMolFormula(true_mol) == "C14H16N4O2"
    print(f"[PASS] Audited A1IJ6 CCD artifact: cumulene BZGASCWVHGFRKP-QMMMGPOBSA-N (C14H14N4O2, MW 270.29) vs. true benzenoid {true_ik} (C14H16N4O2, MW 272.31)")


def reconstruct_ccd_3d_mol(pdb_id: str, ccd_id: str) -> tuple[Chem.Mol, np.ndarray, str, Any]:
    """Build 3D RDKit Mol directly from RCSB CCD CIF bond graph + experimental PDB 3D coordinates."""
    ccd_p = download_ccd(ccd_id)
    pdb_p = PDB_DIR / f"{pdb_id}.cif"
    assert pdb_p.exists(), f"Missing cached PDB mmCIF: {pdb_p.name} (run Pillar 3 first)"

    lines = ccd_p.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms, bonds = [], []
    in_a, in_b = False, False
    for l in lines:
        if l.startswith("_chem_comp_atom.pdbx_ordinal"):
            in_a = True
            continue
        if l.startswith("_chem_comp_bond.pdbx_ordinal"):
            in_b = True
            continue
        if l.startswith("#"):
            in_a = False
            in_b = False
            continue
        if in_a and l.startswith(ccd_id + " "):
            p = l.split()
            if p[3] != "H":
                chg = int(p[4]) if p[4].lstrip("-").isdigit() else 0
                atoms.append((p[1], p[3], chg))
        if in_b and l.startswith(ccd_id + " "):
            p = l.split()
            if not p[1].startswith("H") and not p[2].startswith("H"):
                bonds.append((p[1], p[2], p[3], p[4]))

    parser = MMCIFParser(QUIET=True)
    st = parser.get_structure(pdb_id, str(pdb_p))[0]
    focal_ch = next(c for c in st if any(r.resname.strip() == ccd_id for r in c))
    lres = next(r for r in focal_ch if r.resname.strip() == ccd_id)
    coord_map = {a.get_name().strip(): a.get_coord().astype(float) for a in lres.get_atoms() if (a.element or "").strip().upper() != "H"}

    # All rigid protein + catalytic cofactor heavy atoms (excluding crystal buffers/water)
    prot_coords = np.array(
        [
            a.get_coord().astype(float)
            for c in st
            for r in c
            if (r.id[0] == " " or r.resname.strip() in ("HEM", "HEC", "FES"))
            for a in r.get_atoms()
            if (a.element or "").strip().upper() != "H"
        ],
        dtype=float,
    )

    rw = Chem.RWMol()
    name_to_idx: dict[str, int] = {}
    for aname, el, chg in atoms:
        if aname not in coord_map:
            continue
        atom = Chem.Atom(el.capitalize() if len(el) > 1 else el)
        atom.SetFormalCharge(chg)
        atom.SetProp("pdb_name", aname)
        name_to_idx[aname] = rw.AddAtom(atom)

    bt_map = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for a1, a2, bo, arom in bonds:
        if a1 in name_to_idx and a2 in name_to_idx:
            bt = Chem.BondType.AROMATIC if arom == "Y" else bt_map.get(bo, Chem.BondType.SINGLE)
            rw.AddBond(name_to_idx[a1], name_to_idx[a2], bt)
            if arom == "Y":
                rw.GetAtomWithIdx(name_to_idx[a1]).SetIsAromatic(True)
                rw.GetAtomWithIdx(name_to_idx[a2]).SetIsAromatic(True)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for aname, idx in name_to_idx.items():
        x, y, z = coord_map[aname]
        conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    rdCIPLabeler.AssignCIPLabels(mol)

    # Verify 100% 3D stereo + chiral graph isomorphism against RCSB CCD canonical isomeric SMILES
    ccd_smi = parse_ccd_canonical_smiles(ccd_p)
    ccd_mol = Chem.MolFromSmiles(ccd_smi)
    assert ccd_mol is not None
    can_3d = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    can_ccd = Chem.MolToSmiles(ccd_mol, isomericSmiles=True, canonical=True)
    can_3d_flat = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    can_ccd_flat = Chem.MolToSmiles(ccd_mol, isomericSmiles=False, canonical=True)
    assert can_3d_flat == can_ccd_flat, f"Connectivity mismatch for {pdb_id} {ccd_id}: {can_3d_flat} vs {can_ccd_flat}"
    assert can_3d == can_ccd, f"3D stereochemical mismatch for {pdb_id} {ccd_id}: 3D={can_3d} vs CCD={can_ccd}"
    if ccd_id == "A1IJ6":
        audit_a1ij6_ccd_cumulene_artifact(ccd_p, mol)
    return mol, prot_coords, can_3d, focal_ch


def fetch_pubchem_verified(drug_name: str) -> dict[str, Any]:
    cf = CCD_DIR / f"pubchem_{drug_name.lower()}.json"
    if cf.exists():
        d = json.loads(cf.read_text(encoding="utf-8"))
    else:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug_name}/property/SMILES,MolecularFormula,MolecularWeight,InChIKey/JSON"
        r = SESSION.get(url, timeout=30)
        r.raise_for_status()
        d = r.json()
        cf.write_text(json.dumps(d), encoding="utf-8")
        time.sleep(0.2)
    return d["PropertyTable"]["Properties"][0]


def get_cip_tuple(mol: Chem.Mol) -> list[str]:
    m = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(m)
    out = []
    for a in m.GetAtoms():
        if a.HasProp("_CIPCode"):
            out.append(a.GetProp("_CIPCode"))
    return out


def verify_fda_drugs_and_enantiomer_tests(mol_a1ij6: Chem.Mol) -> dict[str, dict[str, Any]]:
    """Verify FDA-approved baxdrostat (8R) & finerenone (4S) against PubChem & 2026 DailyMed Sec 11 + enantiomer rejection tests."""
    bax_pc = fetch_pubchem_verified("baxdrostat")
    fin_pc = fetch_pubchem_verified("finerenone")

    ns = {"hl7": "urn:hl7-org:v3"}
    for brand, setid, exp_formula, exp_stereo in [
        ("BAXFENDY", "b1fc1ee7-facc-4099-b3db-a4c1daeaa4be", "C22H25N3O2", "(8R)"),
        ("KERENDIA", "fc726765-5d5a-4d6e-b037-b847bda9fb7c", "C21H22N4O3", "(4S)"),
    ]:
        xml_p = DM_DIR / f"{brand}_{setid}.xml"
        assert xml_p.exists(), f"Missing cached DailyMed XML {xml_p.name} (run Pillar 2 first)"
        root = ET.fromstring(xml_p.read_bytes())
        sec11 = ""
        for sec in root.findall(".//hl7:section", ns):
            cel = sec.find("hl7:code", ns)
            if cel is not None and cel.attrib.get("code") == "34089-3":
                sec11 = " ".join("".join(sec.itertext()).split())
                break
        assert exp_formula in sec11, f"{brand} Sec 11 missing formula {exp_formula}"
        assert exp_stereo in sec11, f"{brand} Sec 11 missing chiral label {exp_stereo}"

    bax_m = Chem.MolFromSmiles(bax_pc["SMILES"])
    fin_m = Chem.MolFromSmiles(fin_pc["SMILES"])
    assert rdMolDescriptors.CalcMolFormula(bax_m) == "C22H25N3O2" == bax_pc["MolecularFormula"]
    assert rdMolDescriptors.CalcMolFormula(fin_m) == "C21H22N4O3" == fin_pc["MolecularFormula"]
    assert get_cip_tuple(bax_m) == ["R"], f"Expected baxdrostat (8R), got {get_cip_tuple(bax_m)}"
    assert get_cip_tuple(fin_m) == ["S"], f"Expected finerenone (4S), got {get_cip_tuple(fin_m)}"
    assert get_cip_tuple(mol_a1ij6) == ["S"], f"Expected 9GC7 A1IJ6 (2S), got {get_cip_tuple(mol_a1ij6)}"

    # Embedded Enantiomer-Rejection Unit Tests
    bax_wrong = Chem.MolFromSmiles(bax_pc["SMILES"].replace("[C@@H]", "[C@H]"))
    fin_wrong = Chem.MolFromSmiles(fin_pc["SMILES"].replace("[C@@H]", "[C@H]"))
    a1_wrong = Chem.MolFromSmiles(Chem.MolToSmiles(mol_a1ij6, isomericSmiles=True).replace("[C@H]", "[C@@H]"))
    assert get_cip_tuple(bax_wrong) == ["S"] and get_cip_tuple(bax_wrong) != get_cip_tuple(bax_m), "Failed to reject (8S)-baxdrostat!"
    assert get_cip_tuple(fin_wrong) == ["R"] and get_cip_tuple(fin_wrong) != get_cip_tuple(fin_m), "Failed to reject (4R)-finerenone!"
    assert get_cip_tuple(a1_wrong) == ["R"] and get_cip_tuple(a1_wrong) != get_cip_tuple(mol_a1ij6), "Failed to reject (2R)-A1IJ6!"
    print("[PASS] FDA SPL Sec 11 + PubChem stereo auth & enantiomer-rejection tests: (8R)-Baxdrostat, (4S)-Finerenone, (2S)-A1IJ6")

    return {"BAXDROSTAT": bax_pc, "FINERENONE": fin_pc}


def calc_descriptors(mol: Chem.Mol) -> dict[str, Any]:
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(Descriptors.TPSA(mol))
    hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    hba = int(rdMolDescriptors.CalcNumHBA(mol))
    rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed = float(QED.qed(mol))
    pains = len(CAT_PAINS.GetMatches(mol))
    brenk = len(CAT_BRENK.GetMatches(mol))
    ro5 = int(mw > 500.0) + int(clogp > 5.0) + int(hbd > 5) + int(hba > 10)
    cip = ",".join(get_cip_tuple(mol)) or "achiral"
    inchikey = Chem.MolToInchiKey(mol)
    return {
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "inchikey": inchikey,
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rot,
        "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "pains_alerts": pains,
        "brenk_alerts": brenk,
        "ro5_violations": ro5,
        "cip_stereo": cip,
    }


def screen_series_a_9gc7(
    smi: str,
    ref_mol: Chem.Mol,
    core_smarts: str,
    prot_coords: np.ndarray,
    n_confs: int = 50,
    require_pass: bool = True,
) -> dict[str, Any]:
    """Deterministic core-pinned ETKDGv3 + MMFF94s 3D cavity-resculpting screen on rigid 9GC7."""
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"Invalid SMILES: {smi}"
    rdCIPLabeler.AssignCIPLabels(mol)

    core_q = Chem.MolFromSmarts(core_smarts)
    ref_match = ref_mol.GetSubstructMatch(core_q)
    cand_match = mol.GetSubstructMatch(core_q)
    assert ref_match and cand_match and len(ref_match) == len(cand_match), "Series A core SMARTS match failed"

    ref_conf = ref_mol.GetConformer()
    coord_dict = {cand_match[i]: ref_conf.GetAtomPosition(ref_match[i]) for i in range(len(ref_match))}

    mol_h = Chem.AddHs(mol)
    cand_set = set(cand_match)
    changed_idxs = [i for i in range(mol.GetNumAtoms()) if i not in cand_set]
    for ci, ri in zip(cand_match, ref_match):
        if mol.GetAtomWithIdx(ci).GetAtomicNum() != ref_mol.GetAtomWithIdx(ri).GetAtomicNum():
            changed_idxs.append(ci)

    best_mod_clear = -1.0
    best_rmsd = 99.0
    best_all_clear = -1.0
    n_valid = 0

    for seed in range(1, n_confs + 1):
        ps = AllChem.ETKDGv3()
        ps.randomSeed = seed * 17
        ps.SetCoordMap(coord_dict)
        cid = AllChem.EmbedMolecule(mol_h, ps)
        if cid < 0:
            continue
        mp = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if mp is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp, confId=cid)
            for ci in cand_match:
                ff.MMFFAddPositionConstraint(ci, 0.0, 1000.0)
            ff.Minimize(maxIts=300)
        rmsd = float(AllChem.AlignMol(mol_h, ref_mol, prbCid=cid, refCid=0, atomMap=list(zip(cand_match, ref_match))))
        if rmsd > 0.15:
            continue
        n_valid += 1
        conf = mol_h.GetConformer(cid)
        all_coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
        mod_coords = np.array([list(conf.GetAtomPosition(i)) for i in changed_idxs], dtype=float)
        all_min = float(np.min(np.linalg.norm(all_coords[:, None, :] - prot_coords[None, :, :], axis=2)))
        mod_min = float(np.min(np.linalg.norm(mod_coords[:, None, :] - prot_coords[None, :, :], axis=2)))
        if mod_min > best_mod_clear:
            best_mod_clear = mod_min
            best_rmsd = rmsd
            best_all_clear = all_min

    passed = bool(n_valid > 0 and best_rmsd <= 0.15 and best_mod_clear >= 3.00)
    if require_pass:
        assert passed, f"Series A analog failed rigid-9GC7 screen: rmsd={best_rmsd:.3f}, mod_clear={best_mod_clear:.2f}"
    return {
        "passed_3d_screen": passed,
        "core_pinned_atoms": len(cand_match),
        "n_valid_conformers": n_valid,
        "core_rmsd_A": round(best_rmsd, 3),
        "rigid_min_clearance_A": round(best_mod_clear, 2),
        "all_atom_min_contact_A": round(best_all_clear, 2),
        "gln404_polar_dist_A": np.nan,
        "tyr485_oh_acc_dist_A": np.nan,
    }


def screen_series_b_6xz9(
    smi: str,
    ref_mol: Chem.Mol,
    prot_coords: np.ndarray,
    gln404_polar: np.ndarray,
    tyr485_oh: np.ndarray,
    n_confs: int = 50,
) -> dict[str, Any]:
    """Deterministic core+ring-pinned 3D screen on rigid 6XZ9 asserting BOTH Gln404 <= 4.15 A
    and Tyr485.OH H-bond acceptor <= 3.25 A, plus modified-atom rigid-6XZ9 clearance >= 3.00 A.
    """
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"Invalid SMILES: {smi}"
    rdCIPLabeler.AssignCIPLabels(mol)

    smarts_mapped = "CC1(C)c2cc(Cl)ccc2C(=O)N1c3cncc(OC4CN(C4)C(=O)[c:1]5:[#6,#7,#8:2]:[#6,#7,#8:3]:[#6,#7,#8:4]:[#6,#7,#8:5]:5)c3"
    q5 = Chem.MolFromSmarts(smarts_mapped)
    map_pos = {a.GetAtomMapNum(): a.GetIdx() for a in q5.GetAtoms() if a.GetAtomMapNum() > 0}
    o4w_names = {a.GetIdx(): a.GetProp("pdb_name") for a in ref_mol.GetAtoms()}

    ref_match = None
    for m_tup in ref_mol.GetSubstructMatches(q5, uniquify=False):
        if [o4w_names[m_tup[map_pos[k]]] for k in (1, 2, 3, 4, 5)] == ["C27", "C28", "N29", "N30", "C31"]:
            ref_match = m_tup
            break
    assert ref_match is not None, "Failed to match O4W 31-atom core+ring template"

    # Select candidate mapping placing a non-protonated N/O H-bond acceptor at N29 (slot 3)
    # and an exocyclic Gln404-contacting substituent at N30/C30 (slot 4)
    cand_match = None
    for m_tup in mol.GetSubstructMatches(q5, uniquify=False):
        a_n29 = mol.GetAtomWithIdx(m_tup[map_pos[3]])
        a_n30 = mol.GetAtomWithIdx(m_tup[map_pos[4]])
        if a_n29.GetAtomicNum() in (7, 8) and a_n29.GetTotalNumHs() == 0 and a_n30.GetDegree() >= 3:
            cand_match = m_tup
            break
    assert cand_match is not None, f"Failed to align Series B heterocycle onto N29/N30 pharmacophore: {smi}"

    ref_conf = ref_mol.GetConformer()
    coord_dict = {cand_match[i]: ref_conf.GetAtomPosition(ref_match[i]) for i in range(len(ref_match))}

    mol_h = Chem.AddHs(mol)
    cand_set = set(cand_match)
    changed_idxs = [i for i in range(mol.GetNumAtoms()) if i not in cand_set]
    for ci, ri in zip(cand_match, ref_match):
        ca, ra = mol.GetAtomWithIdx(ci), ref_mol.GetAtomWithIdx(ri)
        if ca.GetAtomicNum() != ra.GetAtomicNum() or ca.GetTotalNumHs() != ra.GetTotalNumHs():
            changed_idxs.append(ci)

    best = None
    n_valid = 0
    for seed in range(1, n_confs + 1):
        ps = AllChem.ETKDGv3()
        ps.randomSeed = seed * 17
        ps.SetCoordMap(coord_dict)
        cid = AllChem.EmbedMolecule(mol_h, ps)
        if cid < 0:
            continue
        mp = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        if mp is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp, confId=cid)
            for ci in cand_match:
                ff.MMFFAddPositionConstraint(ci, 0.0, 1000.0)
            ff.Minimize(maxIts=300)
        rmsd = float(AllChem.AlignMol(mol_h, ref_mol, prbCid=cid, refCid=0, atomMap=list(zip(cand_match, ref_match))))
        if rmsd > 0.15:
            continue
        n_valid += 1
        conf = mol_h.GetConformer(cid)
        all_coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
        mod_coords = np.array([list(conf.GetAtomPosition(i)) for i in changed_idxs], dtype=float)
        all_min = float(np.min(np.linalg.norm(all_coords[:, None, :] - prot_coords[None, :, :], axis=2)))
        mod_min = float(np.min(np.linalg.norm(mod_coords[:, None, :] - prot_coords[None, :, :], axis=2)))
        d_gln404 = float(np.min(np.linalg.norm(all_coords[:, None, :] - gln404_polar[None, :, :], axis=2)))
        d_tyr485 = float(np.linalg.norm(all_coords[cand_match[map_pos[3]]] - tyr485_oh))
        if best is None or mod_min > best[0]:
            best = (mod_min, rmsd, all_min, d_gln404, d_tyr485)

    assert best is not None and n_valid > 0, f"No valid conformers for Series B analog {smi}"
    mod_min, rmsd, all_min, d_gln404, d_tyr485 = best
    assert rmsd <= 0.15, f"Series B RMSD {rmsd:.3f} > 0.15 A"
    assert mod_min >= 3.00, f"Series B modified-atom clearance {mod_min:.2f} < 3.00 A"
    assert d_gln404 <= 4.15, f"Series B lost Gln404 contact ({d_gln404:.2f} > 4.15 A)"
    assert d_tyr485 <= 3.25, f"Series B lost Tyr485.OH H-bond ({d_tyr485:.2f} > 3.25 A)"

    return {
        "passed_3d_screen": True,
        "core_pinned_atoms": len(cand_match),
        "n_valid_conformers": n_valid,
        "core_rmsd_A": round(rmsd, 3),
        "rigid_min_clearance_A": round(mod_min, 2),
        "all_atom_min_contact_A": round(all_min, 2),
        "gln404_polar_dist_A": round(d_gln404, 2),
        "tyr485_oh_acc_dist_A": round(d_tyr485, 2),
    }


def main() -> None:
    # 1. Reconstruct and verify all 7 CCD crystal ligands
    ccd_mols: dict[str, tuple[Chem.Mol, np.ndarray, str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for pdb_id, ccd_id, cid_name, label in CCD_BENCHMARKS:
        mol, prot_coords, can_smi, focal_ch = reconstruct_ccd_3d_mol(pdb_id, ccd_id)
        ccd_mols[pdb_id] = (mol, prot_coords, can_smi, focal_ch)
        desc = calc_descriptors(mol)
        conf = mol.GetConformer()
        lc = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=float)
        nat_min = round(float(np.min(np.linalg.norm(lc[:, None, :] - prot_coords[None, :, :], axis=2))), 2)
        d_q404, d_y485 = np.nan, np.nan
        if pdb_id == "6XZ9":
            q_pol = np.array([focal_ch[404]["OE1"].get_coord(), focal_ch[404]["NE2"].get_coord()], dtype=float)
            y_oh = focal_ch[485]["OH"].get_coord().astype(float)
            d_q404 = round(float(np.min(np.linalg.norm(lc[:, None, :] - q_pol[None, :, :], axis=2))), 2)
            acc_idx = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8)]
            d_y485 = round(float(np.min(np.linalg.norm(lc[acc_idx] - y_oh[None, :], axis=1))), 2)
        rows.append(
            {
                "compound_id": cid_name,
                "series": "Reference_Crystal_CCD",
                "target_axis": "NR3C2" if pdb_id in ("9GC7", "5MWP", "6L88", "5MWY", "2AB2") else "CYP11B2",
                "template_pdb": pdb_id,
                "template_ligand": ccd_id,
                "modification_site": label,
                "smiles": can_smi,
                "stereo_verified": True,
                "passed_3d_screen": True,
                "core_pinned_atoms": mol.GetNumAtoms(),
                "core_rmsd_A": 0.0,
                "rigid_min_clearance_A": nat_min,
                "all_atom_min_contact_A": nat_min,
                "gln404_polar_dist_A": d_q404,
                "tyr485_oh_acc_dist_A": d_y485,
                "n_valid_conformers": 1,
                **desc,
            }
        )
    print("[PASS] Pillar 4A: 7/7 RCSB CCD crystal ligands verified 100% 3D-stereo + chiral graph isomorphic")

    # 2. Verify FDA-approved baxdrostat & finerenone + enantiomer-rejection unit tests
    fda = verify_fda_drugs_and_enantiomer_tests(ccd_mols["9GC7"][0])
    for name, axis, note in [
        ("BAXDROSTAT", "CYP11B2", "FDA Approved May 15, 2026 (BAXFENDY, NDA219878, SPL v4 Sep 18, 2026, (8R))"),
        ("FINERENONE", "NR3C2", "FDA Approved Jul 9, 2021 / HF Jul 11, 2025 / T1DM Sep 16, 2026 (KERENDIA, NDA215341, (4S))"),
    ]:
        smi = Chem.MolToSmiles(Chem.MolFromSmiles(fda[name]["SMILES"]), isomericSmiles=True, canonical=True)
        mol = Chem.MolFromSmiles(smi)
        desc = calc_descriptors(mol)
        rows.append(
            {
                "compound_id": f"FDA_Ref_{name.title()}",
                "series": "Reference_FDA_Approved",
                "target_axis": axis,
                "template_pdb": "DailyMed_Sec11",
                "template_ligand": f"PubChem_CID_{fda[name]['CID']}",
                "modification_site": note,
                "smiles": smi,
                "stereo_verified": True,
                "passed_3d_screen": True,
                "core_pinned_atoms": np.nan,
                "core_rmsd_A": np.nan,
                "rigid_min_clearance_A": np.nan,
                "all_atom_min_contact_A": np.nan,
                "gln404_polar_dist_A": np.nan,
                "tyr485_oh_acc_dist_A": np.nan,
                "n_valid_conformers": np.nan,
                **desc,
            }
        )

    # Verify exact solvent exposure of 6XZ9 O4W exit atoms from tracked Pillar 3 CSV
    atom_sasa = pd.read_csv(BASE_DIR / "pdb_aldosterone_atom_sasa.csv")
    o4w_o26 = float(atom_sasa[(atom_sasa["pdb"] == "6XZ9") & (atom_sasa["atom_name"] == "O26")]["exposed_frac_pct"].iloc[0])
    o4w_c32 = float(atom_sasa[(atom_sasa["pdb"] == "6XZ9") & (atom_sasa["atom_name"] == "C32")]["exposed_frac_pct"].iloc[0])
    o4w_c31 = float(atom_sasa[(atom_sasa["pdb"] == "6XZ9") & (atom_sasa["atom_name"] == "C31")]["exposed_frac_pct"].iloc[0])
    assert o4w_o26 > 30.0 and o4w_c32 > 10.0 and o4w_c31 > 9.0, f"Unexpected 6XZ9 exit-atom SASA: O26={o4w_o26}, C32={o4w_c32}, C31={o4w_c31}"

    # 3. Series A (NR3C2-OPT-1..3: cavity-resculpting edits inside closed-H12 1.46 A 9GC7 A1IJ6)
    # Explicitly orient C5-C6 ([cH][cH]) vs C8-C9 ([c][c;D3]) to prevent 180-deg benzene flip symmetry!
    ref_9gc7, prot_9gc7, _, _ = ccd_mols["9GC7"]
    smarts_A = "[#6][C@H]([#7]c1[cH][cH]c(C#N)c[c;D3]1)C(=O)NC(N)=O"
    series_a = [
        (
            "NR3C2-OPT-1",
            "C[C@H](Nc1ccc(C#N)c(F)c1C2CC2)C(=O)NC(N)=O",
            "C8-F fluoro-benzonitrile cavity-resculpting edit facing Phe829",
        ),
        (
            "NR3C2-OPT-2",
            "C[C@H](Nc1ccc(C#N)c(F)c1C(C)C)C(=O)NC(N)=O",
            "C8-F + C10-C12->isopropyl cavity-resculpting edit in Phe829/Met852 pocket",
        ),
        (
            "NR3C2-OPT-3",
            "C[C@H](Nc1ccc(C#N)cc1C(F)F)C(=O)NC(N)=O",
            "C10-C12->CHF2 difluoromethyl bioisostere in Met807/Met852 pocket",
        ),
    ]
    for cid, raw_smi, site_desc in series_a:
        mol = Chem.MolFromSmiles(raw_smi)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        assert get_cip_tuple(mol) == ["S"], f"{cid} lost (2S) chirality!"
        desc = calc_descriptors(mol)
        assert 1.40 <= desc["clogp"] <= 2.80, f"{cid} cLogP {desc['clogp']} outside 1.40-2.80 intracellular band"
        assert 90.0 <= desc["tpsa"] <= 110.0 and desc["hbd"] <= 3 and desc["qed"] >= 0.72
        assert desc["pains_alerts"] == 0 and desc["brenk_alerts"] == 0 and desc["ro5_violations"] == 0
        scr = screen_series_a_9gc7(can_smi, ref_9gc7, smarts_A, prot_9gc7, require_pass=True)
        rows.append(
            {
                "compound_id": cid,
                "series": "Series_A_NR3C2_9GC7",
                "target_axis": "NR3C2",
                "template_pdb": "9GC7",
                "template_ligand": "A1IJ6",
                "modification_site": f"{site_desc} (cLogP {desc['clogp']:.2f}, QED {desc['qed']:.3f}, mod-atom {scr['rigid_min_clearance_A']:.2f} A)",
                "smiles": can_smi,
                "stereo_verified": True,
                **scr,
                **desc,
            }
        )

    # 3b. Explicitly audit and log 4 rejected steric probes inside closed-H12 9GC7 (< 3.00 A clearance)
    rejected_probes = [
        ("NR3C2-PROBE-cBu", "C[C@H](Nc1ccc(C#N)cc1C2CCC2)C(=O)NC(N)=O", "Rejected steric probe: cyclobutyl at C10-C12"),
        ("NR3C2-PROBE-Oxet", "C[C@H](Nc1ccc(C#N)cc1C2COC2)C(=O)NC(N)=O", "Rejected steric probe: oxetanyl at C10-C12"),
        ("NR3C2-PROBE-cPent", "C[C@H](Nc1ccc(C#N)cc1C2CCCC2)C(=O)NC(N)=O", "Rejected steric probe: cyclopentyl at C10-C12"),
        ("NR3C2-PROBE-tBu", "C[C@H](Nc1ccc(C#N)cc1C(C)(C)C)C(=O)NC(N)=O", "Rejected steric probe: tert-butyl at C10-C12"),
    ]
    print("\n=== Rejected Rigid-9GC7 Steric Probes (< 3.00 A Modified-Atom Clearance) ===")
    for pid_name, raw_smi, p_desc in rejected_probes:
        mol = Chem.MolFromSmiles(raw_smi)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        desc = calc_descriptors(mol)
        scr = screen_series_a_9gc7(can_smi, ref_9gc7, smarts_A, prot_9gc7, require_pass=False)
        assert not scr["passed_3d_screen"] and scr["rigid_min_clearance_A"] < 3.00, f"Expected steric probe {pid_name} to fail < 3.00 A!"
        print(f"  [REJECTED] {pid_name:18s}: mod-atom clearance = {scr['rigid_min_clearance_A']:.2f} A (< 3.00 A), core RMSD = {scr['core_rmsd_A']:.3f} A")
        rows.append(
            {
                "compound_id": pid_name,
                "series": "Rejected_Steric_Probe_9GC7",
                "target_axis": "NR3C2",
                "template_pdb": "9GC7",
                "template_ligand": "A1IJ6",
                "modification_site": f"{p_desc} (rejected: mod-atom {scr['rigid_min_clearance_A']:.2f} A < 3.00 A)",
                "smiles": can_smi,
                "stereo_verified": True,
                **scr,
                **desc,
            }
        )

    # 4. Series B (CYP11B2-OPT-4..6 on rigid 2.77 A 6XZ9 O4W preserving BOTH Gln404 & Tyr485.OH!)
    ref_6xz9, prot_6xz9, _, ch_6xz9 = ccd_mols["6XZ9"]
    gln404_polar = np.array([ch_6xz9[404]["OE1"].get_coord(), ch_6xz9[404]["NE2"].get_coord()], dtype=float)
    tyr485_oh = ch_6xz9[485]["OH"].get_coord().astype(float)

    series_b = [
        (
            "CYP11B2-OPT-4",
            "CC1(C)c2cc(Cl)ccc2C(=O)N1c3cncc(OC4CN(C(=O)c5nnc(C)[nH]5)C4)c3",
            "5-methyl-1,2,4-triazole-3-carbonyl (tautomer-agnostic) exit (preserves Gln404 & Tyr485)",
        ),
        (
            "CYP11B2-OPT-5",
            "CC1(C)c2cc(Cl)ccc2C(=O)N1c3cncc(OC4CN(C(=O)c5nnc(N)o5)C4)c3",
            "5-amino-1,3,4-oxadiazole-2-carbonyl exit (NH2->Gln404.OE1 & N->Tyr485)",
        ),
        (
            "CYP11B2-OPT-6",
            "CC1(C)c2cc(Cl)ccc2C(=O)N1c3cncc(OC4CN(C(=O)c5cnn(C)n5)C4)c3",
            "2-methyl-2H-1,2,3-triazole-4-carbonyl C31->N exit (preserves Gln404 & Tyr485)",
        ),
    ]
    for cid, raw_smi, site_desc in series_b:
        mol = Chem.MolFromSmiles(raw_smi)
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        desc = calc_descriptors(mol)
        assert desc["clogp"] < 3.27 and desc["tpsa"] <= 130.0
        assert desc["pains_alerts"] == 0 and desc["brenk_alerts"] == 0 and desc["ro5_violations"] == 0
        scr = screen_series_b_6xz9(can_smi, ref_6xz9, prot_6xz9, gln404_polar, tyr485_oh)
        rows.append(
            {
                "compound_id": cid,
                "series": "Series_B_CYP11B2_6XZ9",
                "target_axis": "CYP11B2",
                "template_pdb": "6XZ9",
                "template_ligand": "O4W",
                "modification_site": f"{site_desc} (Gln404 {scr['gln404_polar_dist_A']:.2f} A, Tyr485 {scr['tyr485_oh_acc_dist_A']:.2f} A, mod-atom {scr['rigid_min_clearance_A']:.2f} A)",
                "smiles": can_smi,
                "stereo_verified": True,
                **scr,
                **desc,
            }
        )

    df = pd.DataFrame(rows)
    out = BASE_DIR / "aldosterone_analog_candidates.csv"
    df.to_csv(out, index=False)
    print(f"\n[PASS] Pillar 4B: wrote {out.name} ({len(df)} total rows: 9 refs + 6 clash-free analogs + 4 rejected steric probes)")
    print(
        df[
            [
                "compound_id", "series", "passed_3d_screen", "mw", "clogp", "tpsa", "qed", "fsp3",
                "core_rmsd_A", "rigid_min_clearance_A", "all_atom_min_contact_A", "gln404_polar_dist_A", "tyr485_oh_acc_dist_A",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
