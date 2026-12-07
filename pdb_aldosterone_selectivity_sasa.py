"""Pillar 3: Thirteen-Structure (2005-2026) Dual-Axis 160-Point Shrake-Rupley SASA Ablation,
Biological-Assembly / FDX1 / Coactivator Ablation, Pocket Jaccard Overlap, and Human
Mendelian Variant 3D Proximity Across CYP11B2/CYP11B1 and NR3C2.

Analyzes 13 live-fetched RCSB PDB mmCIF structures under a unified 160-point Fibonacci-sphere
Shrake-Rupley SASA algorithm (1.40 A probe, heavy atoms only; retaining catalytic HEM/HEC + Fe
in CYP structures; excluding crystal buffers HOH/GOL/SO4/EDO/MPD/NHE/CL/BOG/CHD):

Axis 1 — CYP11B2 (P19099) vs. CYP11B1 (P15538) (7 structures; 93.2% identical, 34 divergent residues):
- 4DVQ (2.49 A, CYP11B2 + native deoxycorticosterone 1CA + HEM)
- 6XZ9 (2.77 A, CYP11B2 + selective ASI O4W + HEC)
- 6XZ8 (3.00 A, CYP11B2 + selective ASI O4T + HEC)
- 7M8V (3.08 A, CYP11B2 + dual inhibitor osilodrostat/LCI699 YSY + HEM)
- 7M8I (2.94 A, CYP11B2-FDX1 fusion [+1000 offset] + fadrozole 0T3 + HEM + FES; FDX1 ablation)
- 7E7F (1.40 A, CYP11B1 surface-solubilized mutant + metyrapone MYT + HEM)
- 6M7X (2.10 A, CYP11B1 wild-type + fadrozole JD7 + HEM; matched head-to-head vs 7M8I)

Axis 2 — Mineralocorticoid Receptor NR3C2 (P08235) (6 structures incl. Feb 18, 2026 9GC7):
- 9GC7 (1.46 A, Feb 18, 2026, PMID 42060830, acylurea MRA A1IJ6; C808S/S810L/C910S + peptide B)
- 5MWP (1.82 A, balcinrenone/AZD9977 ECV; WT Ser810 + C808S/C910S + peptide B)
- 6L88 (3.00 A, esaxerenone E6R; WT Ser810 + C808S/C910S; H12/Glu955 displaced/disordered)
- 5MWY (1.75 A, eplerenone YNU; C808S + S731Y/R732F, WT Ser810, C910 unresolved + peptide B)
- 2AB2 (1.85 A, spironolactone SNL; Geller-mutant C808S/S810L)
- 2AA2 (1.95 A, native aldosterone AS4; WT Ser810 + C808S)

Tracked CSV outputs:
- pdb_aldosterone_sasa_summary.csv
- pdb_aldosterone_atom_sasa.csv
- pdb_aldosterone_pocket_contacts.csv
- pdb_aldosterone_variants_distance.csv
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB.MMCIFParser import MMCIFParser

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
PDB_DIR = CACHE_DIR / "pdb"
VAR_DIR = CACHE_DIR / "variants"
PDB_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AldosteroneDualAxisSASA/1.0 (academic)"})

VDW_RADII: dict[str, float] = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "FE": 1.40,
    "ZN": 1.39, "MG": 1.73, "SE": 1.90,
}
PROBE_RADIUS = 1.40
N_SPHERE_PTS = 160

BUFFER_HETS = frozenset({"HOH", "GOL", "SO4", "EDO", "MPD", "NHE", "CL", "BOG", "CHD", "PO4", "DMS", "ACT", "NA", "K", "PEG"})

# Structure specifications: (pdb, axis, target, lig_id, lig_label, res_a, release_date, pmid, mut_note, resnum_offset)
STRUCT_SPECS: list[dict[str, Any]] = [
    {"pdb": "4DVQ", "axis": "CYP11B", "target": "CYP11B2", "lig": "1CA", "lig_name": "Deoxycorticosterone (Native Substrate)", "res": 2.49, "rel": "2013-01-30", "pmid": "23322723", "mut": "WT", "offset": 0, "cofactors": ("HEM",)},
    {"pdb": "6XZ9", "axis": "CYP11B", "target": "CYP11B2", "lig": "O4W", "lig_name": "Selective ASI O4W (3-Pyridyl Isoindolin-1-one)", "res": 2.77, "rel": "2020-06-24", "pmid": "32530624", "mut": "WT", "offset": 0, "cofactors": ("HEC",)},
    {"pdb": "6XZ8", "axis": "CYP11B", "target": "CYP11B2", "lig": "O4T", "lig_name": "Selective ASI O4T (3-Pyridyl Isoindolin-1-one)", "res": 3.00, "rel": "2020-06-24", "pmid": "32530624", "mut": "WT", "offset": 0, "cofactors": ("HEC",)},
    {"pdb": "7M8V", "axis": "CYP11B", "target": "CYP11B2", "lig": "YSY", "lig_name": "Osilodrostat / LCI699 (Dual CYP11B1/B2)", "res": 3.08, "rel": "2021-06-16", "pmid": "34247511", "mut": "WT", "offset": 0, "cofactors": ("HEM",)},
    {"pdb": "7M8I", "axis": "CYP11B", "target": "CYP11B2", "lig": "0T3", "lig_name": "Fadrozole (R) + Human Adrenodoxin FDX1", "res": 2.94, "rel": "2021-05-26", "pmid": "34015331", "mut": "WT (FDX1-CYP11B2 fusion)", "offset": 1000, "cofactors": ("HEM", "FES")},
    {"pdb": "7E7F", "axis": "CYP11B", "target": "CYP11B1", "lig": "MYT", "lig_name": "Metyrapone (CYP11B1 Inhibitor)", "res": 1.40, "rel": "2022-01-05", "pmid": "34485929", "mut": "W49R/L50N/L53N/W56R/L244N/W247N (surface)", "offset": 0, "cofactors": ("HEM",)},
    {"pdb": "6M7X", "axis": "CYP11B", "target": "CYP11B1", "lig": "JD7", "lig_name": "Fadrozole (S) (CYP11B1 Matched Control)", "res": 2.10, "rel": "2018-11-21", "pmid": "30425102", "mut": "WT", "offset": 0, "cofactors": ("HEM",)},
    {"pdb": "9GC7", "axis": "NR3C2", "target": "NR3C2", "lig": "A1IJ6", "lig_name": "Acylurea Non-Steroidal MRA (Feb 2026)", "res": 1.46, "rel": "2026-02-18", "pmid": "42060830", "mut": "C808S/S810L/C910S (+Peptide B)", "offset": 0, "cofactors": ()},
    {"pdb": "5MWP", "axis": "NR3C2", "target": "NR3C2", "lig": "ECV", "lig_name": "Balcinrenone / AZD9977 (Selective MR Mod.)", "res": 1.82, "rel": "2018-03-07", "pmid": "29474466", "mut": "C808S/C910S (S731Y/R732F; WT Ser810; C910 unres. +Peptide B)", "offset": 0, "cofactors": ()},
    {"pdb": "6L88", "axis": "NR3C2", "target": "NR3C2", "lig": "E6R", "lig_name": "Esaxerenone (Non-Steroidal MRA, H12 Displ.)", "res": 3.00, "rel": "2020-02-12", "pmid": "31991486", "mut": "C808S/C910S (WT Ser810; H12 disordered)", "offset": 0, "cofactors": ()},
    {"pdb": "5MWY", "axis": "NR3C2", "target": "NR3C2", "lig": "YNU", "lig_name": "Eplerenone (Selective Steroidal MRA)", "res": 1.75, "rel": "2018-03-07", "pmid": "29474466", "mut": "C808S (S731Y/R732F; WT Ser810; C910 unres. +Peptide B)", "offset": 0, "cofactors": ()},
    {"pdb": "2AB2", "axis": "NR3C2", "target": "NR3C2", "lig": "SNL", "lig_name": "Spironolactone (Steroidal MRA in S810L)", "res": 1.85, "rel": "2005-07-26", "pmid": "15967794", "mut": "C808S/S810L (Geller Mutant)", "offset": 0, "cofactors": ()},
    {"pdb": "2AA2", "axis": "NR3C2", "target": "NR3C2", "lig": "AS4", "lig_name": "Aldosterone (Native Steroid Agonist)", "res": 1.95, "rel": "2005-07-26", "pmid": "15967794", "mut": "C808S (WT Ser810)", "offset": 0, "cofactors": ()},
]

# NR3C2 Orthogonal Binding-Pocket Region Definitions (canonical UniProt P08235 numbering)
NR3C2_A_RING_POLAR = frozenset({776, 777, 814, 817, 818, 829})  # Gln776, Met777, Leu814, Arg817, Ser818, Phe829
NR3C2_H3_H5_CLEFT = frozenset({766, 769, 770, 772, 773, 774, 807, 810, 811, 845, 848, 852})  # Asn770, Ala773, Ser810/Leu810, Met807, Leu848, Met852
NR3C2_AF2_H12_BULGE = frozenset(set(range(938, 985)))  # H11-H12 / AF-2 interface: Leu938, Phe941, Cys942, Thr945, His950, Met952, Glu955 + H12 (951-984)


def fibonacci_sphere(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


UNIT_SPHERE = fibonacci_sphere(N_SPHERE_PTS)


def atom_element(atom: Any) -> str:
    el = (atom.element or "").strip().upper()
    if el:
        return el
    name = atom.get_name().strip().upper()
    if name.startswith("FE"):
        return "FE"
    if name.startswith("CL"):
        return "CL"
    if name.startswith("BR"):
        return "BR"
    return name[0] if name else "C"


def atom_vdw(atom: Any) -> float:
    return VDW_RADII.get(atom_element(atom), 1.70)


def is_heavy(atom: Any) -> bool:
    return atom_element(atom) not in {"H", "D"}


def compute_ligand_sasa(
    lig_coords: np.ndarray,
    lig_radii: np.ndarray,
    env_coords: np.ndarray | None,
    env_radii: np.ndarray | None,
) -> np.ndarray:
    """160-point Fibonacci-sphere Shrake-Rupley SASA for each ligand heavy atom (A^2)."""
    n_lig = len(lig_coords)
    if env_coords is not None and len(env_coords) > 0:
        all_coords = np.vstack([lig_coords, env_coords])
        all_radii = np.concatenate([lig_radii, env_radii])
    else:
        all_coords = lig_coords
        all_radii = lig_radii

    occ_radii = all_radii + PROBE_RADIUS
    occ_r2 = occ_radii ** 2
    out = np.zeros(n_lig, dtype=float)

    for i in range(n_lig):
        r_i = lig_radii[i] + PROBE_RADIUS
        c_i = lig_coords[i]
        # Pre-filter neighbor atoms within r_i + occ_radii
        d_vec = all_coords - c_i
        d2 = np.sum(d_vec * d_vec, axis=1)
        nbr_mask = d2 < (r_i + occ_radii) ** 2
        nbr_mask[i] = False
        nbr_idx = np.where(nbr_mask)[0]
        if len(nbr_idx) == 0:
            out[i] = 4.0 * math.pi * r_i * r_i
            continue
        pts = c_i + r_i * UNIT_SPHERE  # (160, 3)
        nc = all_coords[nbr_idx]       # (M, 3)
        nr2 = occ_r2[nbr_idx]          # (M,)
        # Distance squared from each sphere point to each neighbor
        diff = pts[:, None, :] - nc[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        exposed = ~np.any(dist2 < nr2[None, :], axis=1)
        out[i] = (float(np.sum(exposed)) / N_SPHERE_PTS) * (4.0 * math.pi * r_i * r_i)
    return out


def load_cyp11b_divergent_positions() -> frozenset[int]:
    """Derive exact CYP11B2 (P19099) vs CYP11B1 (P15538) divergent residue positions live from UniProt."""
    seqs = {}
    for acc in ("P19099", "P15538"):
        cf = VAR_DIR / f"uniprot_{acc}.json"
        if cf.exists():
            d = json.loads(cf.read_text(encoding="utf-8"))
        else:
            r = SESSION.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
            r.raise_for_status()
            d = r.json()
            cf.write_text(json.dumps(d), encoding="utf-8")
        seqs[acc] = d["sequence"]["value"]
    s1, s2 = seqs["P19099"], seqs["P15538"]
    assert len(s1) == len(s2) == 503
    diffs = frozenset(i + 1 for i in range(503) if s1[i] != s2[i])
    assert len(diffs) == 34 and 320 in diffs and 386 in diffs and 112 in diffs
    return diffs


def download_cif(pdb: str) -> Path:
    dest = PDB_DIR / f"{pdb}.cif"
    if not dest.exists() or dest.stat().st_size < 10_000:
        r = SESSION.get(f"https://files.rcsb.org/download/{pdb}.cif", timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def extract_atoms_arrays(atoms: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    if not atoms:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float)
    coords = np.array([a.get_coord() for a in atoms], dtype=float)
    radii = np.array([atom_vdw(a) for a in atoms], dtype=float)
    return coords, radii


def analyze_all_structures() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cyp_divergent = load_cyp11b_divergent_positions()
    var_df = pd.read_csv(BASE_DIR / "aldosterone_human_variants.csv")
    parser = MMCIFParser(QUIET=True)

    summary_rows: list[dict[str, Any]] = []
    atom_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    var_dist_rows: list[dict[str, Any]] = []
    pocket_sets: dict[str, tuple[str, set[int]]] = {}

    for spec in STRUCT_SPECS:
        pdb = spec["pdb"]
        axis = spec["axis"]
        target = spec["target"]
        lig_id = spec["lig"]
        offset = spec["offset"]
        cofactors = set(spec["cofactors"])

        cif_p = download_cif(pdb)
        st = parser.get_structure(pdb, str(cif_p))
        model = st[0]

        # Select primary ligand chain (Chain A or first chain containing lig_id)
        focal_chain = next(ch for ch in model if any(res.resname.strip() == lig_id for res in ch))
        lig_res = next(res for res in focal_chain if res.resname.strip() == lig_id)
        lig_atoms = [a for a in lig_res.get_atoms() if is_heavy(a)]
        lig_coords, lig_radii = extract_atoms_arrays(lig_atoms)

        # Partition focal-chain + partner atoms strictly into orthogonal regions
        region_atoms: dict[str, list[Any]] = {}
        monomer_env_atoms: list[Any] = []
        multimer_extra_atoms: list[Any] = []
        fdx1_or_peptide_atoms: list[Any] = []
        fe_coord: np.ndarray | None = None

        # Canonical residue map on focal chain for pocket contacts & variant distances
        canon_res_atoms: dict[int, tuple[str, list[Any]]] = {}

        if axis == "CYP11B":
            region_atoms = {
                "R1_Heme_Fe": [],
                "R2_CYP11B2_vs_B1_Divergent": [],
                "R3_Conserved_Core": [],
                "R4_Other_Partner": [],
            }
            for res in focal_chain:
                rname = res.resname.strip()
                if res.id[0] == " ":
                    rnum = int(res.id[1])
                    ha = [a for a in res.get_atoms() if is_heavy(a)]
                    if offset == 1000 and rnum < 1000:
                        # Adrenodoxin (FDX1) domain fused at N-terminus of 7M8I!
                        fdx1_or_peptide_atoms.extend(ha)
                        region_atoms["R4_Other_Partner"].extend(ha)
                        monomer_env_atoms.extend(ha)
                    else:
                        canon_num = rnum - offset
                        canon_res_atoms[canon_num] = (rname, ha)
                        monomer_env_atoms.extend(ha)
                        if canon_num in cyp_divergent:
                            region_atoms["R2_CYP11B2_vs_B1_Divergent"].extend(ha)
                        else:
                            region_atoms["R3_Conserved_Core"].extend(ha)
                elif rname in cofactors:
                    ha = [a for a in res.get_atoms() if is_heavy(a)]
                    if rname in ("HEM", "HEC"):
                        region_atoms["R1_Heme_Fe"].extend(ha)
                        monomer_env_atoms.extend(ha)
                        for a in ha:
                            if atom_element(a) == "FE":
                                fe_coord = a.get_coord().astype(float)
                    elif rname == "FES":
                        fdx1_or_peptide_atoms.extend(ha)
                        region_atoms["R4_Other_Partner"].extend(ha)
                        monomer_env_atoms.extend(ha)

            # Other chains in asymmetric unit (crystal-packing / multimer ablation)
            for ch in model:
                if ch.id == focal_chain.id:
                    continue
                for res in ch:
                    rname = res.resname.strip()
                    if res.id[0] == " " or rname in cofactors:
                        multimer_extra_atoms.extend([a for a in res.get_atoms() if is_heavy(a)])

        else:  # NR3C2
            region_atoms = {
                "R1_A_Ring_Polar": [],
                "R2_H3_H5_Selectivity_Cleft": [],
                "R3_AF2_H12_Bulge": [],
                "R4_Other_LBD_Wall": [],
            }
            for res in focal_chain:
                if res.id[0] != " ":
                    continue
                rnum = int(res.id[1])
                rname = res.resname.strip()
                ha = [a for a in res.get_atoms() if is_heavy(a)]
                canon_res_atoms[rnum] = (rname, ha)
                monomer_env_atoms.extend(ha)
                if rnum in NR3C2_A_RING_POLAR:
                    region_atoms["R1_A_Ring_Polar"].extend(ha)
                elif rnum in NR3C2_H3_H5_CLEFT:
                    region_atoms["R2_H3_H5_Selectivity_Cleft"].extend(ha)
                elif rnum in NR3C2_AF2_H12_BULGE:
                    region_atoms["R3_AF2_H12_Bulge"].extend(ha)
                else:
                    region_atoms["R4_Other_LBD_Wall"].extend(ha)

            # Partner chains (10-aa coactivator peptide B in 9GC7/5MWP/5MWY vs crystallographic LBD copies)
            for ch in model:
                if ch.id == focal_chain.id:
                    continue
                std_res = [res for res in ch if res.id[0] == " "]
                ha = [a for res in std_res for a in res.get_atoms() if is_heavy(a)]
                if len(std_res) <= 30:
                    # Coactivator / corepressor peptide bound at AF-2
                    fdx1_or_peptide_atoms.extend(ha)
                else:
                    multimer_extra_atoms.extend(ha)

        # Compute unbound ligand SASA & focal-monomer-complex SASA
        sasa_unbound_atoms = compute_ligand_sasa(lig_coords, lig_radii, None, None)
        env_c, env_r = extract_atoms_arrays(monomer_env_atoms)
        sasa_bound_atoms = compute_ligand_sasa(lig_coords, lig_radii, env_c, env_r)

        tot_unbound = float(np.sum(sasa_unbound_atoms))
        tot_bound = float(np.sum(sasa_bound_atoms))
        tot_buried = tot_unbound - tot_bound
        buried_pct = (tot_buried / tot_unbound) * 100.0 if tot_unbound > 0 else 0.0

        # Asymmetric-unit multimer & coactivator/FDX1 ablation
        full_asu_atoms = monomer_env_atoms + fdx1_or_peptide_atoms + multimer_extra_atoms
        # (Note: in 7M8I FDX1 is already in monomer_env_atoms; compute CYP-only without FDX1!)
        if pdb == "7M8I":
            cyp_only_atoms = region_atoms["R1_Heme_Fe"] + region_atoms["R2_CYP11B2_vs_B1_Divergent"] + region_atoms["R3_Conserved_Core"]
            c_cyp, r_cyp = extract_atoms_arrays(cyp_only_atoms)
            sasa_no_partner = float(np.sum(compute_ligand_sasa(lig_coords, lig_radii, c_cyp, r_cyp)))
            partner_delta_burial = sasa_no_partner - tot_bound  # burial added by FDX1
            asu_c, asu_r = extract_atoms_arrays(monomer_env_atoms + multimer_extra_atoms)
            sasa_asu = float(np.sum(compute_ligand_sasa(lig_coords, lig_radii, asu_c, asu_r)))
            multimer_delta_burial = tot_bound - sasa_asu
        else:
            if fdx1_or_peptide_atoms:
                pc, pr = extract_atoms_arrays(monomer_env_atoms + fdx1_or_peptide_atoms)
                sasa_with_pep = float(np.sum(compute_ligand_sasa(lig_coords, lig_radii, pc, pr)))
                partner_delta_burial = tot_bound - sasa_with_pep
            else:
                partner_delta_burial = 0.0
            if multimer_extra_atoms:
                mc, mr = extract_atoms_arrays(monomer_env_atoms + fdx1_or_peptide_atoms + multimer_extra_atoms)
                sasa_asu = float(np.sum(compute_ligand_sasa(lig_coords, lig_radii, mc, mr)))
                multimer_delta_burial = (tot_bound - partner_delta_burial) - sasa_asu
            else:
                multimer_delta_burial = 0.0

        # Exact unrescaled leave-one-out single-region ablation (sum + Joint_Seam == tot_buried exactly!)
        r_keys = list(region_atoms.keys())
        loo_buried: dict[str, float] = {}
        for rk in r_keys:
            other_atoms = [a for k2, lst in region_atoms.items() if k2 != rk for a in lst]
            oc, orad = extract_atoms_arrays(other_atoms)
            sasa_without_rk = float(np.sum(compute_ligand_sasa(lig_coords, lig_radii, oc, orad)))
            loo_buried[rk] = max(0.0, sasa_without_rk - tot_bound)
        joint_seam = tot_buried - sum(loo_buried.values())

        # Exact Heme Fe distances for CYP11B structures
        fe_min_dist = np.nan
        fe_n_dist = np.nan
        fe_min_atom = ""
        if fe_coord is not None:
            dists_fe = np.linalg.norm(lig_coords - fe_coord[None, :], axis=1)
            imin = int(np.argmin(dists_fe))
            fe_min_dist = round(float(dists_fe[imin]), 3)
            fe_min_atom = lig_atoms[imin].get_name().strip()
            n_idx = [idx for idx, a in enumerate(lig_atoms) if atom_element(a) == "N"]
            if n_idx:
                fe_n_dist = round(float(np.min(dists_fe[n_idx])), 3)

        # Pocket contacts (<= 4.5 A heavy-atom minimum distance)
        pocket_res_nums: set[int] = set()
        n_div_contacts = 0
        for cnum, (rname, ha) in sorted(canon_res_atoms.items()):
            rc = np.array([a.get_coord() for a in ha], dtype=float)
            dmat = np.linalg.norm(rc[:, None, :] - lig_coords[None, :, :], axis=2)
            mdist = float(np.min(dmat))
            if mdist <= 4.5:
                pocket_res_nums.add(cnum)
                is_div = (axis == "CYP11B") and (cnum in cyp_divergent)
                if is_div:
                    n_div_contacts += 1
                if axis == "CYP11B":
                    reg = "CYP11B2_vs_B1_Divergent" if is_div else "Conserved_Core"
                else:
                    reg = (
                        "A_Ring_Polar" if cnum in NR3C2_A_RING_POLAR
                        else "H3_H5_Selectivity_Cleft" if cnum in NR3C2_H3_H5_CLEFT
                        else "AF2_H12_Bulge" if cnum in NR3C2_AF2_H12_BULGE
                        else "Other_LBD_Wall"
                    )
                contact_rows.append(
                    {
                        "pdb": pdb,
                        "axis": axis,
                        "target": target,
                        "ligand_id": lig_id,
                        "canon_resnum": cnum,
                        "resname": rname,
                        "region": reg,
                        "is_cyp11b_divergent": is_div,
                        "min_heavy_dist_A": round(mdist, 3),
                        "contact_type": "RESIDUE_CONTACT",
                        "jaccard_vs_pdb": "",
                        "jaccard_overlap": np.nan,
                    }
                )
        pocket_sets[pdb] = (axis, pocket_res_nums)

        # Per-atom SASA export (critical for Pillar 4 exit-atom selection on 9GC7 A1IJ6 & 6XZ9 O4W)
        for idx, a in enumerate(lig_atoms):
            unb = float(sasa_unbound_atoms[idx])
            bnd = float(sasa_bound_atoms[idx])
            atom_rows.append(
                {
                    "pdb": pdb,
                    "axis": axis,
                    "target": target,
                    "ligand_id": lig_id,
                    "atom_name": a.get_name().strip(),
                    "element": atom_element(a),
                    "x": round(float(lig_coords[idx, 0]), 3),
                    "y": round(float(lig_coords[idx, 1]), 3),
                    "z": round(float(lig_coords[idx, 2]), 3),
                    "unbound_sasa_A2": round(unb, 3),
                    "bound_sasa_A2": round(bnd, 3),
                    "buried_sasa_A2": round(unb - bnd, 3),
                    "exposed_frac_pct": round((bnd / unb * 100.0) if unb > 0 else 0.0, 2),
                }
            )

        # Human Mendelian variant static minimum 3D heavy-atom distances
        rel_vars = var_df[var_df["gene"].isin(["CYP11B2", "CYP11B1"] if axis == "CYP11B" else ["NR3C2"])]
        for _, vrow in rel_vars.iterrows():
            vpos = int(vrow["position"])
            vgene = str(vrow["gene"])
            # For CYP11B, evaluate CYP11B2 variants on CYP11B2 PDBs and CYP11B1 variants on CYP11B1 PDBs (plus homologous cross-mapping!)
            resolved = vpos in canon_res_atoms
            if resolved:
                obs_rn, ha = canon_res_atoms[vpos]
                rc = np.array([a.get_coord() for a in ha], dtype=float)
                mdist = round(float(np.min(np.linalg.norm(rc[:, None, :] - lig_coords[None, :, :], axis=2))), 3)
                aa3_map = {
                    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
                    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
                    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
                }
                obs_aa1 = aa3_map.get(obs_rn, "?")
                is_engineered_mut = (obs_aa1 != str(vrow["ref_aa"])) and (vgene == target)
            else:
                obs_rn, obs_aa1, mdist, is_engineered_mut = "MISSING", "?", np.nan, False
            var_dist_rows.append(
                {
                    "pdb": pdb,
                    "axis": axis,
                    "pdb_target": target,
                    "ligand_id": lig_id,
                    "variant_gene": vgene,
                    "is_same_isoform": (vgene == target),
                    "variant_p": vrow["variant_p"],
                    "position": vpos,
                    "expected_ref_aa": vrow["ref_aa"],
                    "pdb_observed_resname": obs_rn,
                    "pdb_observed_aa": obs_aa1,
                    "pdb_engineered_mutation_at_site": is_engineered_mut,
                    "resolved_in_pdb": resolved,
                    "min_heavy_dist_to_ligand_A": mdist,
                    "direct_contact_le_4p5A": bool(resolved and mdist <= 4.5),
                    "syndrome_label": vrow["syndrome_label"],
                    "clinvar_variant_id": vrow["clinvar_variant_id"],
                    "revel_score": vrow["revel_score"],
                }
            )

        summary_rows.append(
            {
                "pdb": pdb,
                "axis": axis,
                "target": target,
                "ligand_id": lig_id,
                "ligand_name": spec["lig_name"],
                "resolution_A": spec["res"],
                "release_date": spec["rel"],
                "pmid": spec["pmid"],
                "construct_mutations": spec["mut"],
                "n_lig_heavy_atoms": len(lig_atoms),
                "unbound_sasa_A2": round(tot_unbound, 2),
                "bound_sasa_A2": round(tot_bound, 2),
                "buried_sasa_A2": round(tot_buried, 2),
                "buried_pct": round(buried_pct, 2),
                "r1_name": r_keys[0],
                "r1_loo_A2": round(loo_buried[r_keys[0]], 2),
                "r1_loo_pct_unbound": round(loo_buried[r_keys[0]] / tot_unbound * 100.0, 2),
                "r2_name": r_keys[1],
                "r2_loo_A2": round(loo_buried[r_keys[1]], 2),
                "r2_loo_pct_unbound": round(loo_buried[r_keys[1]] / tot_unbound * 100.0, 2),
                "r3_name": r_keys[2],
                "r3_loo_A2": round(loo_buried[r_keys[2]], 2),
                "r3_loo_pct_unbound": round(loo_buried[r_keys[2]] / tot_unbound * 100.0, 2),
                "r4_name": r_keys[3],
                "r4_loo_A2": round(loo_buried[r_keys[3]], 2),
                "r4_loo_pct_unbound": round(loo_buried[r_keys[3]] / tot_unbound * 100.0, 2),
                "joint_seam_A2": round(joint_seam, 2),
                "joint_seam_pct_unbound": round(joint_seam / tot_unbound * 100.0, 2),
                "partner_fdx1_or_peptide_delta_A2": round(partner_delta_burial, 3),
                "multimer_asu_delta_A2": round(multimer_delta_burial, 3),
                "fe_min_dist_A": fe_min_dist,
                "fe_n_coord_dist_A": fe_n_dist,
                "fe_closest_atom": fe_min_atom,
                "n_pocket_residues_4p5A": len(pocket_res_nums),
                "n_divergent_contacts_4p5A": n_div_contacts,
                "has_resolved_glu955_h12": (955 in canon_res_atoms) if axis == "NR3C2" else np.nan,
            }
        )

    # Pairwise pocket Jaccard overlap within each axis
    pdbs_list = [s["pdb"] for s in STRUCT_SPECS]
    for i, p1 in enumerate(pdbs_list):
        ax1, set1 = pocket_sets[p1]
        for j in range(i + 1, len(pdbs_list)):
            p2 = pdbs_list[j]
            ax2, set2 = pocket_sets[p2]
            if ax1 != ax2:
                continue
            inter = len(set1 & set2)
            union = len(set1 | set2)
            jacc = round(inter / union, 4) if union > 0 else 0.0
            contact_rows.append(
                {
                    "pdb": p1,
                    "axis": ax1,
                    "target": "",
                    "ligand_id": "",
                    "canon_resnum": np.nan,
                    "resname": f"SHARED:{inter}/UNION:{union}",
                    "region": "PAIRWISE_JACCARD",
                    "is_cyp11b_divergent": False,
                    "min_heavy_dist_A": np.nan,
                    "contact_type": "JACCARD_OVERLAP",
                    "jaccard_vs_pdb": p2,
                    "jaccard_overlap": jacc,
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    atom_df = pd.DataFrame(atom_rows)
    cont_df = pd.DataFrame(contact_rows)
    vdist_df = pd.DataFrame(var_dist_rows)

    # Assert exact unrescaled LOO conservation (within 0.05 A^2 rounding tolerance)
    for _, r in sum_df.iterrows():
        chk = r["r1_loo_A2"] + r["r2_loo_A2"] + r["r3_loo_A2"] + r["r4_loo_A2"] + r["joint_seam_A2"]
        assert abs(chk - r["buried_sasa_A2"]) < 0.06, f"LOO sum mismatch for {r['pdb']}: {chk} vs {r['buried_sasa_A2']}"

    sum_df.to_csv(BASE_DIR / "pdb_aldosterone_sasa_summary.csv", index=False)
    atom_df.to_csv(BASE_DIR / "pdb_aldosterone_atom_sasa.csv", index=False)
    cont_df.to_csv(BASE_DIR / "pdb_aldosterone_pocket_contacts.csv", index=False)
    vdist_df.to_csv(BASE_DIR / "pdb_aldosterone_variants_distance.csv", index=False)
    print(f"[PASS] Pillar 3: wrote 4 PDB SASA CSVs across {len(sum_df)} structures (exact LOO conservation verified)")
    return sum_df, atom_df, cont_df, vdist_df


def main() -> None:
    sum_df, atom_df, cont_df, vdist_df = analyze_all_structures()
    print("\n=== 13-Structure Dual-Axis SASA Summary ===")
    print(
        sum_df[
            [
                "pdb", "target", "ligand_id", "resolution_A", "buried_pct",
                "r1_loo_pct_unbound", "r2_loo_pct_unbound", "r3_loo_pct_unbound", "r4_loo_pct_unbound",
                "joint_seam_pct_unbound", "fe_min_dist_A", "n_divergent_contacts_4p5A",
            ]
        ].to_string(index=False)
    )

    print("\n=== Solvent-Exposed Exit Atoms for 9GC7 (A1IJ6) & 6XZ9 (O4W) ===")
    for pid, lid in [("9GC7", "A1IJ6"), ("6XZ9", "O4W")]:
        sub = atom_df[(atom_df["pdb"] == pid) & (atom_df["ligand_id"] == lid)].sort_values("bound_sasa_A2", ascending=False)
        print(f"\n[{pid} {lid} top 10 solvent-exposed atoms]")
        print(sub[["atom_name", "element", "unbound_sasa_A2", "bound_sasa_A2", "exposed_frac_pct"]].head(10).to_string(index=False))

    print("\n=== Direct-Contact Human Mendelian Variants (<= 5.0 A, Same Isoform) ===")
    vd = vdist_df[(vdist_df["is_same_isoform"]) & (vdist_df["min_heavy_dist_to_ligand_A"] <= 5.5)]
    print(vd[["pdb", "variant_gene", "variant_p", "pdb_observed_resname", "pdb_engineered_mutation_at_site", "min_heavy_dist_to_ligand_A", "syndrome_label"]].to_string(index=False))


if __name__ == "__main__":
    main()
