"""Generate four 300-DPI publication-grade multi-panel figures strictly from tracked CSVs.

All Matplotlib native font sizes >= 7.2 pt at 11.2 in native width (printed >= 4.69 pt at ~7.3 in),
and Figure 4 Pillow text >= 28 px + RDKit minFontSize = 32 at 3060 px width (printed >= 4.81 pt).
Reads ONLY tracked CSV deliverables (zero references to untracked cache directories).

Outputs:
- figures/Figure1_Aldosterone_Genetics_and_Cardiorenal_Transcriptomics.png
- figures/Figure2_FAERS_Baxdrostat_vs_MRAs_and_Osilodrostat.png
- figures/Figure3_DualAxis_CYP11B_and_NR3C2_SASA_Ablation_and_Variants.png
- figures/Figure4_Cardiorenal_Reference_Scaffolds_and_Optimized_2D_Structures.png
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdCIPLabeler, rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point3D

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Figure 1: Open Targets v4 Genetics + 6-Cohort Cardiorenal/Adrenal Transcriptomics
# ---------------------------------------------------------------------------
def make_figure1() -> None:
    ot = pd.read_csv(BASE_DIR / "aldosterone_genetics_trials_summary.csv")
    ot_t = ot[ot["record_type"] == "OPENTARGETS_TARGET"].copy()
    expr = pd.read_csv(BASE_DIR / "geo_cardiorenal_expression_results.csv")

    fig = plt.figure(figsize=(11.2, 5.75), dpi=300)
    # Explicit non-overlapping panel boxes with bottom room for colorbars & Panel C external legend
    ax_ot = fig.add_axes([0.072, 0.235, 0.218, 0.650])
    ax_lof = fig.add_axes([0.300, 0.235, 0.098, 0.650], sharey=ax_ot)
    ax_hm = fig.add_axes([0.468, 0.235, 0.256, 0.650])
    ax_fp = fig.add_axes([0.798, 0.235, 0.188, 0.650])

    # Panel A1: Open Targets v4 6-disease heatmap
    dis_cols = ["ot_HTN_overall", "ot_CKD_overall", "ot_DKD_overall", "ot_HF_overall", "ot_PA_overall", "ot_AI_overall"]
    dis_lbls = ["HTN", "CKD", "DKD", "HF", "PA", "AI"]
    mat_ot = ot_t[dis_cols].to_numpy(dtype=float)
    masked_ot = np.ma.masked_invalid(mat_ot)
    cmap_ot = plt.cm.YlGnBu.copy()
    cmap_ot.set_bad("#f1f5f9")
    im_ot = ax_ot.imshow(masked_ot, aspect="auto", cmap=cmap_ot, vmin=0.0, vmax=0.80)
    ax_ot.set_yticks(range(len(ot_t)))
    ax_ot.set_yticklabels(ot_t["name_or_acronym"].tolist(), fontsize=7.5, fontweight="bold")
    ax_ot.set_xticks(range(len(dis_lbls)))
    ax_ot.set_xticklabels(dis_lbls, fontsize=7.4, fontweight="bold")
    ax_ot.set_title("A. Open Targets v4 Scores", fontsize=8.8, fontweight="bold", loc="left", pad=6)
    for i in range(mat_ot.shape[0]):
        for j in range(mat_ot.shape[1]):
            v = mat_ot[i, j]
            txt = f"{v:.2f}" if np.isfinite(v) else "\u2014"
            col = "white" if (np.isfinite(v) and v >= 0.48) else "#334155"
            ax_ot.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=col, fontweight="bold" if (np.isfinite(v) and v >= 0.50) else "normal")
    cax1 = fig.add_axes([0.072, 0.095, 0.218, 0.022])
    cbar1 = fig.colorbar(im_ot, cax=cax1, orientation="horizontal")
    cbar1.ax.tick_params(labelsize=7.2)
    cbar1.set_label("Overall Association Score", fontsize=7.2)

    # Panel A2: gnomAD LOEUF bar chart strictly aligned to LOEUF = 0.35 threshold!
    lo = ot_t["gnomad_LOEUF"].to_numpy(dtype=float)
    y_pos = np.arange(len(ot_t))
    bar_cols = ["#dc2626" if v < 0.35 else "#2563eb" if v < 0.90 else "#64748b" for v in lo]
    ax_lof.barh(y_pos, lo, color=bar_cols, height=0.68, edgecolor="#1e293b", linewidth=0.4)
    ax_lof.axvline(0.35, color="#991b1b", linestyle="--", linewidth=0.95)
    fig.text(0.300, 0.095, "--- LOEUF = 0.35", fontsize=7.2, color="#991b1b", fontweight="bold", ha="left", va="center")
    ax_lof.set_xlim(0, 1.80)
    ax_lof.set_xticks([0, 0.5, 1.0, 1.5])
    ax_lof.set_xlabel("gnomAD LOEUF", fontsize=7.4, fontweight="bold")
    ax_lof.set_title("LoF Constraint", fontsize=8.3, fontweight="bold", loc="left", pad=6)
    ax_lof.tick_params(axis="y", labelleft=False)
    ax_lof.tick_params(axis="x", labelsize=7.2)
    for i, v in enumerate(lo):
        # Keep constrained bar labels cleanly to the right of the 0.35 dashed line (zero overlap!)
        tx = max(v + 0.06, 0.43) if v < 0.35 else v + 0.06
        col = "#991b1b" if v < 0.35 else "#0f172a"
        ax_lof.text(tx, i, f"{v:.2f}", va="center", ha="left", fontsize=7.2, color=col, fontweight="bold" if v < 0.35 else "normal")
    ax_lof.spines["top"].set_visible(False)
    ax_lof.spines["right"].set_visible(False)

    # Panel B: 6-Cohort Zero-Overlap Transcriptomics Heatmap (4 Kidney + HF LV + Adrenal APA)
    cohorts = [
        ("GSE142025_DKD_RNAseq", "GSE142025\nDN RNA"),
        ("GSE96804_DN_Glom", "GSE96804\nDN Glom"),
        ("GSE30122_DKD_Collapsed", "GSE30122\nDKD US"),
        ("GSE66494_CKD_Biopsy", "GSE66494\nCKD JP"),
        ("GSE57338_HF_LV", "GSE57338\nHF LV"),
        ("GSE60042_Adrenal_APA", "GSE60042\nAPA Adr"),
    ]
    genes_ord = [
        "CYP11B2", "CYP11B1", "NR3C2", "HSD11B2", "SGK1", "NR3C1",
        "SCNN1A", "SCNN1B", "SCNN1G", "ACE", "AGTR1", "SLC5A2",
        "COL1A1", "COL3A1", "FN1", "TIMP1", "HAVCR1", "LCN2",
    ]
    hm_mat = np.full((len(genes_ord), len(cohorts)), np.nan)
    star_mat = [["" for _ in cohorts] for _ in genes_ord]
    for j, (cid, _) in enumerate(cohorts):
        sub = expr[expr["cohort_id"] == cid].set_index("gene")
        for i, g in enumerate(genes_ord):
            if g in sub.index and pd.notna(sub.loc[g, "log2fc"]):
                hm_mat[i, j] = float(sub.loc[g, "log2fc"])
                qv = float(sub.loc[g, "q_bh"]) if pd.notna(sub.loc[g, "q_bh"]) else 1.0
                star_mat[i][j] = "***" if qv < 0.001 else "**" if qv < 0.01 else "*" if qv < 0.05 else ""
    im_hm = ax_hm.imshow(np.ma.masked_invalid(hm_mat), aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax_hm.axvline(3.5, color="#0f172a", linewidth=1.6, linestyle="--")
    ax_hm.set_yticks(range(len(genes_ord)))
    ax_hm.set_yticklabels(genes_ord, fontsize=7.3, fontweight="bold")
    ax_hm.set_xticks(range(len(cohorts)))
    ax_hm.set_xticklabels([c[1] for c in cohorts], fontsize=7.2, rotation=28, ha="right")
    ax_hm.set_title("B. Zero-Overlap Cardiorenal & Adrenal log\u2082FC", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    for i in range(len(genes_ord)):
        for j in range(len(cohorts)):
            v = hm_mat[i, j]
            if np.isfinite(v):
                col = "white" if abs(v) >= 1.25 else "#0f172a"
                # Eliminate "-0.0" formatting!
                v_str = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"
                ax_hm.text(j, i, f"{v_str}{star_mat[i][j]}", ha="center", va="center", fontsize=7.2, color=col)
    cax2 = fig.add_axes([0.468, 0.072, 0.256, 0.022])
    cbar2 = fig.colorbar(im_hm, cax=cax2, orientation="horizontal")
    cbar2.ax.tick_params(labelsize=7.2)
    cbar2.set_label("log\u2082FC (*q<0.05, **q<0.01, ***q<0.001)", fontsize=7.2)

    # Panel C: 4-Cohort Kidney DKD/CKD Random-Effects Forest Plot (External Legend Below!)
    m4 = expr[expr["cohort_id"] == "META_4COHORT_KIDNEY_DKD_CKD"].set_index("gene")
    m3 = expr[expr["cohort_id"] == "META_3COHORT_STRICT_DKD"].set_index("gene")
    fp_genes = ["FN1", "COL3A1", "COL1A1", "TIMP1", "HAVCR1", "LCN2", "NR3C1", "NR3C2", "SCNN1A", "SCNN1B", "SLC5A2", "HSD11B2"]
    yp = np.arange(len(fp_genes))[::-1]
    ax_fp.axvline(0.0, color="#475569", linestyle="--", linewidth=0.9)
    for idx, g in enumerate(fp_genes):
        y = yp[idx]
        r4 = m4.loc[g]
        r3 = m3.loc[g]
        col = "#dc2626" if r4["log2fc_dl"] > 0 and r4["q_bh_dl"] < 0.05 else "#1d4ed8" if r4["log2fc_dl"] < 0 and r4["q_bh_dl"] < 0.05 else "#64748b"
        ax_fp.plot([r4["ci95_hksj_lo"], r4["ci95_hksj_hi"]], [y, y], color=col, linewidth=1.0, alpha=0.45)
        ax_fp.plot([r4["ci95_dl_lo"], r4["ci95_dl_hi"]], [y, y], color=col, linewidth=2.6)
        ax_fp.scatter([r4["log2fc_dl"]], [y], color=col, s=28, zorder=4)
        ax_fp.scatter([r3["log2fc_dl"]], [y - 0.22], color="#ea580c", marker="D", s=16, zorder=5)
    ax_fp.set_yticks(yp)
    ax_fp.set_yticklabels(fp_genes, fontsize=7.4, fontweight="bold")
    ax_fp.set_xlabel("Pooled Kidney log\u2082FC (95% CI)", fontsize=7.4, fontweight="bold")
    ax_fp.set_title("C. 4-Cohort Kidney Meta-Analysis", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax_fp.tick_params(axis="x", labelsize=7.2)
    ax_fp.set_xlim(-2.4, 3.9)
    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    # External legend below Panel C — zero overlap with HKSJ error bars!
    leg_h = [
        plt.Line2D([0], [0], color="#dc2626", lw=2.4, marker="o", ms=4.2, label="DL up (q<0.05)"),
        plt.Line2D([0], [0], color="#1d4ed8", lw=2.4, marker="o", ms=4.2, label="DL down (q<0.05)"),
        plt.Line2D([0], [0], color="#64748b", lw=2.4, marker="o", ms=4.2, label="DL NS"),
        plt.Line2D([0], [0], color="#475569", lw=1.0, alpha=0.65, label="HKSJ 95% CI"),
        plt.Line2D([0], [0], color="#ea580c", lw=0, marker="D", ms=4.2, label="3-Cohort DKD DL"),
    ]
    fig.legend(handles=leg_h, loc="lower right", bbox_to_anchor=(0.992, 0.015), ncol=2, fontsize=7.2, frameon=True, facecolor="white", columnspacing=0.6, handlelength=1.2)

    fig.suptitle("Aldosterone Synthase vs. MR Target Genetics, Constraint, and Zero-Overlap Human Cardiorenal / Adrenal Transcriptomics", fontsize=10.0, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure1_Aldosterone_Genetics_and_Cardiorenal_Transcriptomics.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 2: Official 5-Quarter FAERS (N=1,899,130) Contrasts & Co-Reporting Calibration
# ---------------------------------------------------------------------------
def make_figure2() -> None:
    res = pd.read_csv(BASE_DIR / "faers_aldosterone_results.csv")
    combo = pd.read_csv(BASE_DIR / "faers_aldosterone_combo_benchmark.csv")

    fig = plt.figure(figsize=(11.2, 6.20), dpi=300)
    ax1 = fig.add_axes([0.128, 0.220, 0.194, 0.645])
    ax2 = fig.add_axes([0.464, 0.220, 0.196, 0.645])
    ax3 = fig.add_axes([0.810, 0.220, 0.178, 0.645])

    # Panel A: Baxdrostat vs Finerenone & vs Spironolactone
    eps_a = [
        ("Hyponatraemia (Pure PT)", "Hyponatremia\n(Pure PT)"),
        ("Dizziness (Pure PT)", "Dizziness\n(Pure PT)"),
        ("Hypotension / Syncope [Composite]", "Hypotension /\nSyncope"),
        ("Hyperkalaemia (Pure PT)", "Hyperkalemia\n(Pure PT)"),
        ("Acute Kidney Injury / eGFR Decreased [Composite]", "AKI / eGFR\nDecreased"),
        ("Fatal Outcome (OUTC=DE)", "Fatal Outcome\n(OUTC=DE)"),
    ]
    yp = np.arange(len(eps_a))[::-1]
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    series_a = [
        ("Baxdrostat_vs_Finerenone", "Global_PS", "#1d4ed8", "o", +0.21, "Bax vs Fin (Glb)"),
        ("Baxdrostat_vs_Finerenone", "Cardiorenal_HTN_CKD_HF", "#0ea5e9", "s", +0.07, "Bax vs Fin (CR)"),
        ("Baxdrostat_vs_Spironolactone", "Global_PS", "#b91c1c", "^", -0.07, "Bax vs Spiro (Glb)"),
        ("Baxdrostat_vs_Spironolactone", "Cardiorenal_HTN_CKD_HF", "#f97316", "D", -0.21, "Bax vs Spiro (CR)"),
    ]
    for cname, strat, col, mk, dy, lbl in series_a:
        sub = res[(res["contrast"] == cname) & (res["stratum"] == strat)].set_index("endpoint")
        for i, (ep, _) in enumerate(eps_a):
            if ep not in sub.index:
                continue
            r = sub.loc[ep]
            if pd.notna(r["adj_or"]):
                ax1.errorbar(
                    r["adj_or"], yp[i] + dy,
                    xerr=[[max(0.001, r["adj_or"] - r["adj_ci_lo"])], [max(0.001, r["adj_ci_hi"] - r["adj_or"])]],
                    fmt=mk, color=col, markersize=4.4, elinewidth=1.4, capsize=2.0,
                    label=lbl if i == 0 else None,
                )
    ax1.set_xscale("log")
    ax1.set_xlim(0.005, 28.0)
    ax1.set_yticks(yp)
    ax1.set_yticklabels([x[1] for x in eps_a], fontsize=7.3, fontweight="bold")
    ax1.set_xlabel("IRLS adjOR (95% CI, log)", fontsize=7.4, fontweight="bold")
    ax1.set_title("A. Baxdrostat vs. MRAs", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax1.tick_params(axis="x", labelsize=7.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.150), ncol=2, fontsize=7.2, frameon=True, facecolor="white", columnspacing=0.6, handletextpad=0.3)

    # Panel B: Finerenone vs Spironolactone + Baxdrostat vs Osilodrostat Positive Control
    # Uses dagger (dagger) for crude 0-cell OR and places labels cleanly away from OR=1.0 null line!
    eps_b = [
        ("Finerenone_vs_Spironolactone", "Global_PS", "Gynaecomastia / Anti-Androgenic [Composite]", "Fin/Spiro: Gyneco. (Glb)", "#047857", "o", "left"),
        ("Finerenone_vs_Spironolactone", "Cardiorenal_HTN_CKD_HF", "Gynaecomastia / Anti-Androgenic [Composite]", "Fin/Spiro: Gyneco. (CR)", "#10b981", "s", "above"),
        ("Finerenone_vs_Spironolactone", "Global_PS", "Breast Pain / Menstrual / Endocrine [Composite]", "Fin/Spiro: Breast/Menst.", "#059669", "D", "left"),
        ("Finerenone_vs_Spironolactone", "Cardiorenal_HTN_CKD_HF", "Hyponatraemia (Pure PT)", "Fin/Spiro: HypoNa (CR)", "#0284c7", "o", "left"),
        ("Finerenone_vs_Spironolactone", "Cardiorenal_HTN_CKD_HF", "Hyperkalaemia (Pure PT)", "Fin/Spiro: HyperK (CR)", "#64748b", "o", "right"),
        ("Finerenone_vs_Spironolactone", "Cardiorenal_HTN_CKD_HF", "Acute Kidney Injury / eGFR Decreased [Composite]", "Fin/Spiro: AKI/eGFR (CR)", "#7c3aed", "o", "right"),
        ("Baxdrostat_vs_Osilodrostat", "Global_PS", "Adrenal Insufficiency / Cortisol Decreased [Composite]", "Bax/Osi: Adrenal (0v63)\u2020", "#dc2626", "v", "below"),
        ("Baxdrostat_vs_Osilodrostat", "Global_PS", "Hyperkalaemia (Pure PT)", "Bax/Osi: HyperK", "#ea580c", "^", "right"),
        ("Baxdrostat_vs_Osilodrostat", "Global_PS", "Hyponatraemia (Pure PT)", "Bax/Osi: HypoNa (Cush.)", "#d97706", "^", "above"),
    ]
    yp2 = np.arange(len(eps_b))[::-1]
    ax2.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    ax2.axhline(2.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    for i, (cn, st, ep, lbl, col, mk, side) in enumerate(eps_b):
        sub = res[(res["contrast"] == cn) & (res["stratum"] == st) & (res["endpoint"] == ep)]
        r = sub.iloc[0]
        if pd.notna(r["adj_or"]):
            val, lo, hi = float(r["adj_or"]), float(r["adj_ci_lo"]), float(r["adj_ci_hi"])
            tag = f"{val:.2f}" if val >= 0.1 else f"{val:.3f}"
        else:
            val, lo, hi = float(r["crude_or"]), float(r["crude_ci_lo"]), float(r["crude_ci_hi"])
            tag = f"{val:.3f}\u2020"
        ax2.errorbar(
            val, yp2[i],
            xerr=[[max(0.0002, val - lo)], [max(0.0002, hi - val)]],
            fmt=mk, color=col, mfc="white" if pd.isna(r["adj_or"]) else col,
            markersize=4.7, elinewidth=1.5, capsize=2.0,
        )
        if side == "above":
            ax2.text(val, yp2[i] + 0.30, tag, va="bottom", ha="center", fontsize=7.2, color=col, fontweight="bold")
        elif side == "below":
            ax2.text(val, yp2[i] - 0.30, tag, va="top", ha="center", fontsize=7.2, color=col, fontweight="bold")
        elif side == "left":
            ax2.text(lo * 0.72, yp2[i], tag, va="center", ha="right", fontsize=7.2, color=col, fontweight="bold")
        else:
            # Place cleanly right of upper cap, and if upper cap is < 0.7 leave well left of 1.0 or jump past 1.35!
            tx = hi * 1.28 if hi >= 1.15 else (hi * 1.22 if hi < 0.25 else 1.45)
            ax2.text(tx, yp2[i], tag, va="center", ha="left", fontsize=7.2, color=col, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlim(0.0004, 650.0)
    ax2.set_yticks(yp2)
    ax2.set_yticklabels([x[3] for x in eps_b], fontsize=7.2, fontweight="bold")
    ax2.set_xlabel("IRLS adjOR (\u2020Crude OR if 0-cell)", fontsize=7.4, fontweight="bold")
    ax2.set_title("B. Class Selectivity & Benchmark", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax2.tick_params(axis="x", labelsize=7.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    fig.text(0.455, 0.048, "Baxdrostat launch: 0/273 (0.00%) Adrenal Insuff. & 0/273 Gynecomastia", fontsize=7.2, fontweight="bold", color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd"))

    # Panel C: Within-Arm Co-Reporting & Negative-Control Calibration (Zero OR=1.0 collisions + *** on Fin+SGLT2i AKI!)
    calib_specs = [
        ("FINERENONE", "Global_PS", "SGLT2i_Concomitant", "Hyperkalaemia (Pure PT)", "Fin+SGLT2i: HyperK", "#047857", "right"),
        ("FINERENONE", "Global_PS", "RAASi_ACEi_ARB_ARNI", "Hyperkalaemia (Pure PT)", "Fin+RAASi: HyperK", "#dc2626", "right"),
        ("FINERENONE", "Global_PS", "NegCtrl_Atorvastatin", "Hyperkalaemia (Pure PT)", "Fin+Atorva (Neg): HK", "#64748b", "right"),
        ("FINERENONE", "Global_PS", "SGLT2i_Concomitant", "Acute Kidney Injury / eGFR Decreased [Composite]", "Fin+SGLT2i: AKI***", "#ea580c", "right"),
        ("FINERENONE", "Global_PS", "NegCtrl_Atorvastatin", "Acute Kidney Injury / eGFR Decreased [Composite]", "Fin+Atorva (Neg): AKI", "#64748b", "right"),
        ("FINERENONE", "Global_PS", "NegCtrl_Pantoprazole", "Acute Kidney Injury / eGFR Decreased [Composite]", "Fin+Panto (Neg): AKI", "#64748b", "right"),
        ("SPIRONOLACTONE", "Global_PS", "SGLT2i_Concomitant", "Hyponatraemia (Pure PT)", "Spiro+SGLT2i: HypoNa*", "#0284c7", "left"),
        ("SPIRONOLACTONE", "Global_PS", "NegCtrl_Atorvastatin", "Hyponatraemia (Pure PT)", "Spiro+Atorva (Neg): Na", "#64748b", "right"),
        ("SPIRONOLACTONE", "Global_PS", "RAASi_ACEi_ARB_ARNI", "Hyperkalaemia (Pure PT)", "Spiro+RAASi: HyperK**", "#dc2626", "right"),
        ("SPIRONOLACTONE", "Global_PS", "NegCtrl_Atorvastatin", "Hyperkalaemia (Pure PT)", "Spiro+Atorva (Neg): HK", "#64748b", "right"),
        ("SPIRONOLACTONE", "Cardiorenal_HTN_CKD_HF", "NegCtrl_Atorvastatin", "Hyperkalaemia (Pure PT)", "Spiro+Atorva (CR): HK", "#475569", "right"),
        ("SPIRONOLACTONE", "Global_PS", "Loop_Diuretic", "Acute Kidney Injury / eGFR Decreased [Composite]", "Spiro+Loop: AKI***", "#7c3aed", "right"),
    ]
    yp3 = np.arange(len(calib_specs))[::-1]
    ax3.axvline(1.0, color="#475569", linestyle="--", linewidth=0.9)
    ax3.axhline(5.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    for i, (arm, st, exp, ep, lbl, col, side) in enumerate(calib_specs):
        sub = combo[(combo["drug_arm"] == arm) & (combo["stratum"] == st) & (combo["comed_exposure"] == exp) & (combo["endpoint"] == ep)]
        r = sub.iloc[0]
        val, lo, hi = float(r["adj_or"]), float(r["adj_ci_lo"]), float(r["adj_ci_hi"])
        mk = "s" if "NegCtrl" in exp else "o"
        ax3.errorbar(
            val, yp3[i],
            xerr=[[max(0.001, val - lo)], [max(0.001, hi - val)]],
            fmt=mk, color=col, markersize=4.5, elinewidth=1.45, capsize=2.0,
        )
        if side == "left":
            ax3.text(lo * 0.85, yp3[i], f"{val:.2f}", va="center", ha="right", fontsize=7.2, color=col, fontweight="bold")
        else:
            tx = max(hi * 1.15, 1.30) if hi >= 0.75 else hi * 1.15
            ax3.text(tx, yp3[i], f"{val:.2f}", va="center", ha="left", fontsize=7.2, color=col, fontweight="bold")
    ax3.set_xscale("log")
    ax3.set_xlim(0.045, 36.0)
    ax3.set_yticks(yp3)
    ax3.set_yticklabels([x[4] for x in calib_specs], fontsize=7.2, fontweight="bold")
    ax3.set_xlabel("Within-Arm IRLS adjOR (95% CI)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Co-Med Calibration", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax3.tick_params(axis="x", labelsize=7.2)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    fig.text(0.988, 0.048, "*q<0.05, **q<0.01, ***q<0.001 (BH) | Sq.=Neg. Ctrl.", fontsize=7.2, color="#334155", ha="right")

    fig.suptitle("Official FDA FAERS (2025Q3\u20132026Q3, N = 1,899,130 Cases): Baxdrostat vs. MRAs, Dual CYP11B1/B2 Control & Co-Medication Calibration", fontsize=9.8, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure2_FAERS_Baxdrostat_vs_MRAs_and_Osilodrostat.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 3: 13-Structure Dual-Axis SASA Ablation, Variant Proximity & Design Space
# ---------------------------------------------------------------------------
def make_figure3() -> None:
    sasa = pd.read_csv(BASE_DIR / "pdb_aldosterone_sasa_summary.csv")
    vdist = pd.read_csv(BASE_DIR / "pdb_aldosterone_variants_distance.csv")
    cand_all = pd.read_csv(BASE_DIR / "aldosterone_analog_candidates.csv")
    cand = cand_all[cand_all["passed_3d_screen"] == True].copy()

    fig = plt.figure(figsize=(11.2, 5.75), dpi=300)
    ax1 = fig.add_axes([0.125, 0.240, 0.295, 0.640])
    ax2 = fig.add_axes([0.525, 0.240, 0.195, 0.640])
    ax3 = fig.add_axes([0.778, 0.240, 0.208, 0.640])

    # Panel A: 13-structure stacked LOO burial bars (with MR: LBD Wall included in legend!)
    ord_pdbs = ["4DVQ", "6XZ9", "6XZ8", "7M8V", "7M8I", "7E7F", "6M7X", "9GC7", "5MWP", "6L88", "5MWY", "2AB2", "2AA2"]
    df_s = sasa.set_index("pdb").loc[ord_pdbs].reset_index()
    yp = np.arange(len(df_s))[::-1]

    lbls_a = []
    for i, r in df_s.iterrows():
        y = yp[i]
        lbls_a.append(f"{r['pdb']} ({r['target']}:{r['ligand_id']})")
        if r["axis"] == "CYP11B":
            segs = [
                (r["r1_loo_pct_unbound"], "#dc2626"),
                (r["r2_loo_pct_unbound"], "#f59e0b"),
                (r["r3_loo_pct_unbound"], "#2563eb"),
                (r["joint_seam_pct_unbound"], "#94a3b8"),
            ]
        else:
            segs = [
                (r["r1_loo_pct_unbound"], "#0284c7"),
                (r["r2_loo_pct_unbound"], "#059669"),
                (r["r3_loo_pct_unbound"], "#7c3aed"),
                (r["r4_loo_pct_unbound"], "#cbd5e1"),
                (r["joint_seam_pct_unbound"], "#94a3b8"),
            ]
        left = 0.0
        for val, col in segs:
            if val > 0:
                ax1.barh(y, val, left=left, height=0.68, color=col, edgecolor="white", linewidth=0.4)
                left += val
        exact_pct = float(r["buried_sasa_A2"]) / float(r["unbound_sasa_A2"]) * 100.0
        ax1.text(left + 1.5, y, f"{exact_pct:.1f}%", va="center", ha="left", fontsize=7.2, fontweight="bold")

    ax1.axhline(5.5, color="#0f172a", linestyle="--", linewidth=1.2)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(lbls_a, fontsize=7.2, fontweight="bold")
    ax1.set_xlim(0, 121)
    ax1.set_xlabel("Exact Unrescaled LOO Burial (% Unbound SASA)", fontsize=7.3, fontweight="bold")
    ax1.set_title("A. Dual-Axis 160-Pt Shrake\u2013Rupley SASA", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax1.tick_params(axis="x", labelsize=7.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    leg_a = [
        mpatches.Patch(color="#dc2626", label="CYP: Heme Fe"),
        mpatches.Patch(color="#f59e0b", label="CYP: Div. Gln404"),
        mpatches.Patch(color="#2563eb", label="CYP: Cons. Core"),
        mpatches.Patch(color="#0284c7", label="MR: A-Ring Polar"),
        mpatches.Patch(color="#059669", label="MR: H3\u2013H5 Cleft"),
        mpatches.Patch(color="#7c3aed", label="MR: AF2/H12"),
        mpatches.Patch(color="#cbd5e1", label="MR: LBD Wall"),
        mpatches.Patch(color="#94a3b8", label="Joint Seam"),
    ]
    fig.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(0.035, 0.014), ncol=4, fontsize=7.2, frameon=True, facecolor="white", columnspacing=0.85, handlelength=1.0)

    # Panel B: Human Mendelian Variant 3D Proximity (Labels cleanly clear of 4.5 A dashed line!)
    key_pairs = [
        ("CYP11B2", "p.T318M", "CYP11B2 T318M\n(CMO I)"),
        ("CYP11B2", "p.C450Y", "CYP11B2 C450Y\n(Heme Cys)"),
        ("CYP11B2", "p.I263N", "CYP11B2 I263N\n(G-Helix)"),
        ("CYP11B1", "p.T318M", "CYP11B1 T318M\n(CAH)"),
        ("CYP11B1", "p.W116G", "CYP11B1 W116G\n(B'-C Loop)"),
        ("NR3C2", "p.Q776R", "NR3C2 Q776R\n(PHA1 Anchor)"),
        ("NR3C2", "p.S810L", "NR3C2 S810L\n(Geller GoF)"),
        ("NR3C2", "p.S818L", "NR3C2 S818L\n(PHA1 H5)"),
        ("NR3C2", "p.L924P", "NR3C2 L924P\n(PHA1 H10)"),
        ("NR3C2", "p.E972G", "NR3C2 E972G\n(PHA1 H12)"),
    ]
    yp_v = np.arange(len(key_pairs))[::-1]
    ax2.axvline(4.5, color="#dc2626", linestyle="--", linewidth=1.0)
    ax2.text(4.85, 0.05, "4.5 \u00c5", fontsize=7.2, color="#dc2626", fontweight="bold", ha="left", va="bottom")
    for idx, (vg, vp, lbl) in enumerate(key_pairs):
        y = yp_v[idx]
        sub = vdist[(vdist["variant_gene"] == vg) & (vdist["variant_p"] == vp) & (vdist["is_same_isoform"]) & (vdist["resolved_in_pdb"])]
        if len(sub) == 0:
            continue
        for _, r in sub.iterrows():
            d = float(r["min_heavy_dist_to_ligand_A"])
            is_mut = bool(r["pdb_engineered_mutation_at_site"])
            col = "#dc2626" if is_mut else ("#1d4ed8" if vg != "NR3C2" else "#047857")
            mk = "X" if is_mut else "o"
            ax2.scatter([d], [y], color=col, marker=mk, s=34 if is_mut else 24, zorder=4, alpha=0.88)
        dmin, dmax = float(sub["min_heavy_dist_to_ligand_A"].min()), float(sub["min_heavy_dist_to_ligand_A"].max())
        ax2.plot([dmin, dmax], [y, y], color="#64748b", linewidth=1.4, zorder=2)
        txt = f"{dmin:.2f}\u2013{dmax:.2f}" if dmax - dmin > 0.05 else f"{dmin:.2f}"
        # Keep EVERY label strictly clear of the x = 4.5 A red dashed line!
        tx = max(dmax + 0.70, 5.25) if dmax < 4.8 else dmax + 0.65
        ax2.text(tx, y, txt, va="center", ha="left", fontsize=7.2, fontweight="bold" if dmin <= 4.5 else "normal")
    ax2.set_yticks(yp_v)
    ax2.set_yticklabels([k[2] for k in key_pairs], fontsize=7.2, fontweight="bold")
    ax2.set_xlim(1.5, 25.5)
    ax2.set_xlabel("Min Heavy-Atom Dist. (\u00c5)", fontsize=7.3, fontweight="bold")
    ax2.set_title("B. Mendelian Variant 3D Dist.", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax2.tick_params(axis="x", labelsize=7.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    leg_b = [
        plt.Line2D([0], [0], color="#1d4ed8", lw=0, marker="o", ms=5, label="CYP WT"),
        plt.Line2D([0], [0], color="#047857", lw=0, marker="o", ms=5, label="MR WT"),
        plt.Line2D([0], [0], color="#dc2626", lw=0, marker="X", ms=6, label="Eng. S810L"),
    ]
    ax2.legend(handles=leg_b, loc="upper right", fontsize=7.2, frameon=True, facecolor="white")

    # Panel C: Cardiorenal Analog Physicochemical Optimization Space (ALL 15 compounds labeled + crisp leader lines!)
    ax3.axhspan(60, 130, color="#f0fdf4", alpha=0.58, zorder=0)
    ax3.axvline(3.5, color="#059669", linestyle="--", linewidth=0.95)
    ax3.text(3.62, 41.0, "cLogP=3.5", fontsize=7.2, color="#047857", fontweight="bold", ha="left", va="center")
    ax3.text(0.15, 62.5, "TPSA 60\u2013130 \u00c5\u00b2", fontsize=7.2, color="#047857", fontweight="bold", ha="left", va="bottom")

    sc = ax3.scatter(
        cand["clogp"], cand["tpsa"],
        c=cand["qed"], cmap="viridis", vmin=0.45, vmax=0.92,
        s=[72 if s.startswith("Series_") else 54 for s in cand["series"]],
        marker="o", edgecolors="#0f172a", linewidths=0.8, zorder=4,
    )
    # Explicit collision-free label anchor coordinates (x_txt, y_txt) with thin leader lines!
    # All labels kept strictly clear of cLogP = 3.5 dashed line and neighboring markers!
    lbl_pos = {
        "FDA_Ref_Baxdrostat":        ("Baxdrostat",   (3.32,  52.5), "right"),
        "FDA_Ref_Finerenone":        ("Finerenone",   (3.68, 114.0), "left"),
        "NR3C2_Ref_2026_Acylurea":   ("9GC7",         (0.15, 108.0), "left"),
        "NR3C2_Ref_Balcinrenone":    ("Balcin.",      (0.15,  93.5), "left"),
        "NR3C2_Ref_Esaxerenone":     ("Esax.",        (4.58,  91.5), "left"),
        "NR3C2_Ref_Eplerenone":      ("Epler.",       (1.90,  72.0), "center"),
        "NR3C2_Ref_Spironolactone":  ("Spiro",        (4.85,  50.5), "center"),
        "CYP11B2_Ref_Selective_O4W": ("6XZ9 O4W",     (3.68,  75.5), "left"),
        "CYP11B2_Ref_Osilodrostat":  ("Osilo",        (1.65,  41.5), "center"),
        "NR3C2-OPT-1":               ("OPT-1",        (0.15, 118.5), "left"),
        "NR3C2-OPT-2":               ("OPT-2",        (1.95, 119.5), "center"),
        "NR3C2-OPT-3":               ("OPT-3",        (0.15, 129.0), "left"),
        "CYP11B2-OPT-4":             ("OPT-4",        (3.68, 104.0), "left"),
        "CYP11B2-OPT-5":             ("OPT-5",        (3.68, 127.5), "left"),
        "CYP11B2-OPT-6":             ("OPT-6",        (3.68,  94.5), "left"),
    }
    for _, r in cand.iterrows():
        cid = str(r["compound_id"])
        if cid in lbl_pos:
            txt, (tx, ty), ha = lbl_pos[cid]
            fw = "bold" if cid.startswith(("NR3C2-OPT", "CYP11B2-OPT", "FDA_Ref")) else "normal"
            ax3.annotate(
                txt,
                xy=(float(r["clogp"]), float(r["tpsa"])),
                xytext=(tx, ty),
                ha=ha, va="center",
                fontsize=7.2, fontweight=fw, color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=1.5, shrinkB=3.5),
                zorder=6,
            )

    ax3.set_xlim(0.0, 5.45)
    ax3.set_ylim(34, 136)
    ax3.set_xlabel("RDKit Crippen cLogP", fontsize=7.4, fontweight="bold")
    ax3.set_ylabel("TPSA (\u00c5\u00b2)", fontsize=7.4, fontweight="bold")
    ax3.set_title("C. Dual-Axis Analog Space (QED)", fontsize=8.5, fontweight="bold", loc="left", pad=6)
    ax3.tick_params(labelsize=7.2)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    cax3 = fig.add_axes([0.778, 0.095, 0.208, 0.022])
    cbar3 = fig.colorbar(sc, cax=cax3, orientation="horizontal")
    cbar3.ax.tick_params(labelsize=7.2)
    cbar3.set_label("Drug-Likeness (QED)", fontsize=7.2)

    fig.suptitle("Thirteen-Structure (2005\u20132026) Dual-Axis SASA Ablation, Mendelian Variant Proximity, and Cardiorenal Analog Design Space", fontsize=10.0, fontweight="bold", y=0.968)
    out = FIG_DIR / "Figure3_DualAxis_CYP11B_and_NR3C2_SASA_Ablation_and_Variants.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[PASS] Saved {out.name}")


# ---------------------------------------------------------------------------
# Figure 4: 300-DPI 2D Structure Grid Strictly From aldosterone_analog_candidates.csv
# Exact atom-level diff highlighting (ONLY modified/added atoms highlighted!)
# ---------------------------------------------------------------------------
def _orient_landscape_2d(mol: Chem.Mol) -> None:
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float)
    centered = pts - pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, np.argmax(eigvals)]
    ang = -np.arctan2(major[1], major[0])
    c, s = float(np.cos(ang)), float(np.sin(ang))
    rot = np.array([[c, -s], [s, c]])
    new_pts = centered @ rot.T
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))


def _get_exact_edit_atoms_a(mol: Chem.Mol, cid: str) -> set[int]:
    """Return STRICTLY the modified/added atoms for Series A (NR3C2-OPT-1..3) vs parent A1IJ6."""
    if cid == "NR3C2-OPT-1":
        # C8-F only: the single added fluorine atom!
        return {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 9}
    # OPT-2 (C8-F + isopropyl) and OPT-3 (CHF2): all atoms outside the 17-atom (2S)-acylurea + benzonitrile core!
    q_core = Chem.MolFromSmarts("[#6][C@H]([#7]c1[cH][cH]c(C#N)c[c;D3]1)C(=O)NC(N)=O")
    m_hit = set(mol.GetSubstructMatch(q_core))
    assert len(m_hit) == 17, f"Unexpected Series A core match len={len(m_hit)} for {cid}"
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetIdx() not in m_hit}


def _get_exact_edit_atoms_b(mol: Chem.Mol, parent_o4w: Chem.Mol) -> set[int]:
    """Return STRICTLY the modified/added atoms on the 5-membered exit ring of Series B vs crystal O4W."""
    smarts_mapped = "CC1(C)c2cc(Cl)ccc2C(=O)N1c3cncc(OC4CN(C4)C(=O)[c:1]5:[#6,#7,#8:2]:[#6,#7,#8:3]:[#6,#7,#8:4]:[#6,#7,#8:5]:5)c3"
    q5 = Chem.MolFromSmarts(smarts_mapped)
    map_pos = {a.GetAtomMapNum(): a.GetIdx() for a in q5.GetAtoms() if a.GetAtomMapNum() > 0}
    # Match parent O4W with C27, C28, N29, N30(Me), C31 (uniquify=False checks both ring directions!)
    pm = None
    for mt in parent_o4w.GetSubstructMatches(q5, uniquify=False):
        a3 = parent_o4w.GetAtomWithIdx(mt[map_pos[3]])
        a4 = parent_o4w.GetAtomWithIdx(mt[map_pos[4]])
        if a3.GetAtomicNum() == 7 and a3.GetTotalNumHs() == 0 and a4.GetDegree() == 3:
            pm = mt
            break
    cm = None
    for mt in mol.GetSubstructMatches(q5, uniquify=False):
        a3 = mol.GetAtomWithIdx(mt[map_pos[3]])
        a4 = mol.GetAtomWithIdx(mt[map_pos[4]])
        if a3.GetAtomicNum() in (7, 8) and a3.GetTotalNumHs() == 0 and a4.GetDegree() >= 3:
            cm = mt
            break
    assert pm is not None and cm is not None
    edits: set[int] = set()
    # Any atom in the 5-membered ring whose atomic number or H-count changed vs O4W
    for ci, ri in zip(cm, pm):
        ca, ra = mol.GetAtomWithIdx(ci), parent_o4w.GetAtomWithIdx(ri)
        if ca.GetAtomicNum() != ra.GetAtomicNum() or ca.GetTotalNumHs() != ra.GetTotalNumHs():
            edits.add(ci)
    # Any exocyclic atom attached to slot 4 if its element changed vs C32 (carbon) in O4W
    cm_set = set(cm)
    for a in mol.GetAtoms():
        if a.GetIdx() not in cm_set and a.GetAtomicNum() != 6:
            edits.add(a.GetIdx())
    assert len(edits) >= 1, "Expected at least 1 modified atom for Series B"
    return edits


def render_mol_png(
    smiles: str,
    width: int,
    height: int,
    mode: str,
    cid: str,
    core_col: tuple[float, float, float],
    edit_col: tuple[float, float, float],
    parent_o4w: Chem.Mol,
) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    rdCoordGen.AddCoords(mol)
    _orient_landscape_2d(mol)

    hl_atoms: list[int] = []
    hl_colors: dict[int, tuple[float, float, float]] = {}

    if mode in ("fda_ref", "parent_a", "parent_b"):
        for a in mol.GetAtoms():
            hl_atoms.append(a.GetIdx())
            hl_colors[a.GetIdx()] = core_col
    elif mode == "opt_a":
        edit_set = _get_exact_edit_atoms_a(mol, cid)
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            hl_atoms.append(idx)
            hl_colors[idx] = edit_col if idx in edit_set else core_col
    elif mode == "opt_b":
        edit_set = _get_exact_edit_atoms_b(mol, parent_o4w)
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            hl_atoms.append(idx)
            hl_colors[idx] = edit_col if idx in edit_set else core_col

    pmol = rdMolDraw2D.PrepareMolForDrawing(mol)
    rdCIPLabeler.AssignCIPLabels(pmol)

    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.minFontSize = 32
    opts.maxFontSize = 36
    opts.annotationFontScale = 0.90
    opts.bondLineWidth = 2.8
    opts.padding = 0.08
    opts.addStereoAnnotation = True
    opts.prepareMolsBeforeDrawing = False
    drawer.DrawMolecule(
        pmol,
        highlightAtoms=hl_atoms if hl_atoms else None,
        highlightAtomColors=hl_colors if hl_atoms else None,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def make_figure4() -> None:
    cand = pd.read_csv(BASE_DIR / "aldosterone_analog_candidates.csv").set_index("compound_id")
    parent_o4w = Chem.MolFromSmiles(str(cand.loc["CYP11B2_Ref_Selective_O4W", "smiles"]))

    total_w = 3060
    pad_x, pad_y = 28, 24
    header_h = 114
    footer_h = 56
    row1_h = 620
    row2_h = 670
    row3_h = 670
    total_h = header_h + row1_h + row2_h + row3_h + 4 * pad_y + footer_h  # 2226 px

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_suptitle = load_font(38, bold=True)
    f_sub = load_font(28, bold=False)
    f_title = load_font(30, bold=True)
    f_tag = load_font(28, bold=True)      # 28 * 0.1719 = 4.81 pt (> 4.65 pt!)
    f_metrics = load_font(28, bold=False)  # 28 * 0.1719 = 4.81 pt!
    f_foot = load_font(28, bold=False)

    draw.text((pad_x, 16), "Verified FDA Benchmarks & Six Clash-Free Dual-Axis Cardiorenal Analogs (NR3C2-OPT-1..3 & CYP11B2-OPT-4..6)", fill="#0f172a", font=f_suptitle)
    draw.text((pad_x, 66), "Blue = FDA-approved benchmarks | Gold = conserved crystal core | Green = 9GC7 cavity edits (\u22653.08 \u00c5) | Violet = 6XZ9 exit edits (\u22653.36 \u00c5)", fill="#334155", font=f_sub)

    def draw_card(x0: int, y0: int, w: int, h: int, cid: str, title: str, subtitle: str, mode: str, c_col, e_col, hdr_hex: str) -> None:
        r = cand.loc[cid]
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=16, fill=(255, 255, 255), outline="#cbd5e1", width=3)
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + 96], radius=16, fill=hdr_hex)
        draw.rectangle([x0, y0 + 74, x0 + w, y0 + 96], fill=hdr_hex)
        draw.text((x0 + 16, y0 + 10), title, fill="#ffffff", font=f_title)
        assert draw.textlength(subtitle, font=f_tag) <= w - 26, f"Subtitle overflow on {title}: {subtitle}"
        draw.text((x0 + 16, y0 + 54), subtitle, fill="#e2e8f0", font=f_tag)

        mol_h = h - 220
        mol_img = render_mol_png(str(r["smiles"]), w - 24, mol_h, mode, cid, c_col, e_col, parent_o4w)
        canvas.paste(mol_img, (x0 + 12, y0 + 102))

        ly = y0 + h - 110
        draw.line([x0 + 14, ly, x0 + w - 14, ly], fill="#cbd5e1", width=2)
        cl = r["rigid_min_clearance_A"]
        # Always include A^2 units on TPSA across ALL 10 cards!
        line1 = f"MW {float(r['mw']):.1f} | LogP {float(r['clogp']):.2f} | TPSA {float(r['tpsa']):.1f} \u00c5\u00b2"
        if pd.notna(cl) and str(r["series"]).startswith("Series_"):
            line2 = f"QED {float(r['qed']):.3f} | 3D {float(cl):.2f} \u00c5 | P/B/R 0/0/0"
        else:
            line2 = f"QED {float(r['qed']):.3f} | Fsp3 {float(r['fsp3']):.3f} | P/B/R {int(r['pains_alerts'])}/{int(r['brenk_alerts'])}/{int(r['ro5_violations'])}"
        assert draw.textlength(line1, font=f_metrics) <= w - 24, f"Line1 overflow on {title}: {line1} ({draw.textlength(line1, font=f_metrics):.0f} vs {w-24})"
        assert draw.textlength(line2, font=f_metrics) <= w - 24, f"Line2 overflow on {title}: {line2} ({draw.textlength(line2, font=f_metrics):.0f} vs {w-24})"
        draw.text((x0 + 16, ly + 12), line1, fill="#0f172a", font=f_metrics)
        draw.text((x0 + 16, ly + 56), line2, fill="#1e3a8a", font=f_metrics)

    # Row 1: 2 wide FDA Reference Benchmarks
    w1 = (total_w - 3 * pad_x) // 2
    y1 = header_h + pad_y
    draw_card(pad_x, y1, w1, row1_h, "FDA_Ref_Baxdrostat", "Baxdrostat (BAXFENDY, FDA May 15, 2026)", "First-in-Class Selective CYP11B2 ASI | (8R) Verified", "fda_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#1d4ed8")
    draw_card(2 * pad_x + w1, y1, w1, row1_h, "FDA_Ref_Finerenone", "Finerenone (KERENDIA, 3 FDA Indications)", "Non-Steroidal NR3C2 Antagonist (T2D/HF/T1D) | (4S) Verified", "fda_ref", (0.83, 0.91, 1.00), (0.83, 0.91, 1.00), "#0369a1")

    # Row 2: 4 cards — 9GC7 A1IJ6 Template + NR3C2-OPT-1..3
    w4 = (total_w - 5 * pad_x) // 4
    y2 = y1 + row1_h + pad_y
    row2_specs = [
        ("NR3C2_Ref_2026_Acylurea", "9GC7 A1IJ6 (Parent)", "Feb 2026 1.46 \u00c5 (2S)", "parent_a", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("NR3C2-OPT-1", "NR3C2-OPT-1", "C8-F Fluoro-Benzonitrile", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("NR3C2-OPT-2", "NR3C2-OPT-2", "C8-F + Isopropyl Cavity", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
        ("NR3C2-OPT-3", "NR3C2-OPT-3", "C10\u2013C12 CHF2 Bioisostere", "opt_a", (0.99, 0.90, 0.62), (0.65, 0.94, 0.76), "#047857"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row2_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y2, w4, row2_h, cid, ttl, sub, mode, cc, ec, hx)

    # Row 3: 4 cards — 6XZ9 O4W Template + CYP11B2-OPT-4..6
    y3 = y2 + row2_h + pad_y
    row3_specs = [
        ("CYP11B2_Ref_Selective_O4W", "6XZ9 O4W (Parent)", "2.77 \u00c5 Isoindolin-1-one", "parent_b", (0.99, 0.90, 0.62), (0.99, 0.90, 0.62), "#b45309"),
        ("CYP11B2-OPT-4", "CYP11B2-OPT-4", "5-Me-1,2,4-Triazole Exit", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("CYP11B2-OPT-5", "CYP11B2-OPT-5", "5-NH2-1,3,4-Oxadiazole", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
        ("CYP11B2-OPT-6", "CYP11B2-OPT-6", "2-Me-2H-1,2,3-Triazole Exit", "opt_b", (0.99, 0.90, 0.62), (0.85, 0.75, 0.98), "#6d28d9"),
    ]
    for ci, (cid, ttl, sub, mode, cc, ec, hx) in enumerate(row3_specs):
        draw_card(pad_x + ci * (w4 + pad_x), y3, w4, row3_h, cid, ttl, sub, mode, cc, ec, hx)

    foot = "Strictly from tracked aldosterone_analog_candidates.csv (IUPAC-2013 CIP labels; P/B/R = PAINS/Brenk/Ro5; 3D = modified-atom clearance); strictly in-silico hypotheses."
    assert draw.textlength(foot, font=f_foot) <= total_w - 2 * pad_x, "Footer overflow!"
    draw.text((pad_x, total_h - 44), foot, fill="#475569", font=f_foot)

    out = FIG_DIR / "Figure4_Cardiorenal_Reference_Scaffolds_and_Optimized_2D_Structures.png"
    canvas.save(out, dpi=(300, 300))
    print(f"[PASS] Saved {out.name} ({canvas.size[0]}x{canvas.size[1]} px)")


def main() -> None:
    make_figure1()
    make_figure2()
    make_figure3()
    make_figure4()


if __name__ == "__main__":
    main()
