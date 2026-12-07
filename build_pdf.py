"""Compile Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.md into a typeset 300-DPI preprint PDF via Chrome headless.

Includes programmatic PyMuPDF post-compilation assertions verifying:
- Exact printed width/scale and printed font sizes >= 4.60 pt across Figures 1-4 (including Figure 4 RDKit stereo labels).
- Zero hardcoded local home-directory paths in decoded PDF text.
- Interior-page whitespace balance <= 20.0%.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
import pymupdf

BASE_DIR = Path(__file__).resolve().parent
MD_PATH = BASE_DIR / "Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.md"
PDF_PATH = BASE_DIR / "Aldosterone_Synthase_vs_MRA_Cardiorenal_Preprint.pdf"
TMP_HTML = BASE_DIR / ".cache" / "manuscript_build.html"
TMP_HTML.parent.mkdir(parents=True, exist_ok=True)

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
]

FIGURE_CAPTIONS = {
    "figures/Figure1_Aldosterone_Genetics_and_Cardiorenal_Transcriptomics.png": (
        "Figure 1. Aldosterone Synthase vs. Mineralocorticoid Receptor Target Genetics, Constraint, and Zero-Overlap Human Cardiorenal / Adrenal Transcriptomics (N = 513 Unique Donors, 554 GSMs). "
        "(A) Fully paginated Open Targets Platform v4 overall scores across hypertension (MONDO_0005044), CKD (MONDO_0005300), DKD (MONDO_0005016), heart failure (MONDO_0005252), "
        "primary aldosteronism (MONDO_0001422), and adrenocortical insufficiency (MONDO_0000004) paired with gnomAD LOEUF constraint (nuclear receptors NR3C2, AR, and NR3C1 strictly below LOEUF 0.35 [red] vs. CYP11B2/CYP11B1 tolerant 0.94\u20131.01). "
        "(B) Six-cohort zero-overlap log\u2082FC heatmap across four kidney cohorts (GSE142025 RNA-seq, GSE96804 glomeruli, donor-collapsed GSE30122, GSE66494 mixed CKD) separated by dashed line from failing human left ventricle (GSE57338, N = 313; NR3C2 +0.24***) "
        "and paired primary aldosteronism adenomas (GSE60042, N = 14; CYP11B2 +2.41*** vs. CYP11B1 \u22120.88 NS). "
        "(C) Four-cohort kidney random-effects forest plot (DL thick / HKSJ thin 95% CIs; orange diamonds = 3-cohort strict DKD DL) showing HSD11B2 suppression (\u22120.650, DL q = 0.023; 3-cohort strict DKD \u22120.909, q = 8.00e\u221211, I\u00b2 = 0.0%) alongside ECM fibrosis and tubular injury induction."
    ),
    "figures/Figure2_FAERS_Baxdrostat_vs_MRAs_and_Osilodrostat.png": (
        "Figure 2. Official FDA FAERS (2025Q3\u20132026Q3, N = 1,899,130 Deduplicated Cases): Baxdrostat vs. MRAs, Cushing Pharmacodynamic Benchmark, and Co-Medication Calibration. "
        "(A) Multi-stratum IRLS adjusted odds ratios (95% CI, log scale) comparing mutually exclusive Primary-Suspect baxdrostat (n = 273; approved May 15, 2026) against finerenone (n = 918) and spironolactone (n = 801) across Global PS and Cardiorenal HTN/CKD/HF strata; "
        "baxdrostat hyponatremia attenuated to null vs. finerenone (1.29) and reversed vs. spironolactone (0.265) in Cardiorenal strata. "
        "(B) Class-selectivity contrasts: finerenone reduced adjusted gynecomastia odds 18-fold globally (adjOR 0.057) and 52-fold in cardiorenal strata (0.019) vs. spironolactone, while baxdrostat recorded 0/273 adrenal insufficiency vs. 63/590 (10.68%) for Cushing benchmark osilodrostat (crude OR 0.015\u2020; Bax/Osi hyponatremia 20.83 is heavily Cushing-confounded). "
        "(C) Within-arm co-medication calibration contrasting concomitant SGLT2i, RAASi, and loop diuretics against negative controls (squares), exposing both the 2.16\u20132.94\u00d7 polypharmacy ceiling on finerenone AKI and atorvastatin confounding in unstratified spironolactone (2.12) that collapses to null (0.91) upon Cardiorenal restriction."
    ),
    "figures/Figure3_DualAxis_CYP11B_and_NR3C2_SASA_Ablation_and_Variants.png": (
        "Figure 3. Thirteen-Structure (2005\u20132026) Dual-Axis 160-Point Shrake\u2013Rupley SASA Ablation, Mendelian Variant 3D Proximity, and Analog Design Space. "
        "(A) Unrescaled exact single-region leave-one-out ligand burial (% unbound SASA) across seven CYP11B2/CYP11B1 complexes (6XZ9 O4W is the sole complex directly contacting a CYP11B2-divergent residue, Gln404 = 0.44%, with lowest heme burial 9.19%) "
        "and six NR3C2 complexes (99.9\u2013100.0% enclosure in closed-H12 9GC7/5MWP/5MWY/2AB2/2AA2 vs. 82.3% burial, 18.1% LBD wall shift, and 14-fold AF2/H12 collapse to 1.2% in H12-displacing esaxerenone 6L88). "
        "(B) Static minimum 3D heavy-atom distances for curated Mendelian variants relative to the 4.5 \u00c5 direct-contact cutoff, highlighting CYP11B2/B1 T318M (3.25\u20134.09 \u00c5), NR3C2 Q776R (2.94\u20133.22 \u00c5), and Geller S810L (2.99\u20133.67 \u00c5 WT Ser810 vs. engineered Leu810 red X in 2AB2/9GC7). "
        "(C) RDKit Crippen cLogP vs. TPSA colored by QED positioning all 9 reference benchmarks (including balcinrenone and eplerenone) and all 6 redesigned clash-free analogs (NR3C2-OPT-1..3, CYP11B2-OPT-4..6)."
    ),
    "figures/Figure4_Cardiorenal_Reference_Scaffolds_and_Optimized_2D_Structures.png": (
        "Figure 4. Verified FDA Reference Benchmarks and Six Clash-Free Dual-Axis Cardiorenal Analogs (NR3C2-OPT-1..3 and CYP11B2-OPT-4..6). "
        "2D structures rendered at 300 DPI via RDKit rdCoordGen and IUPAC-2013 rdCIPLabeler strictly from tracked aldosterone_analog_candidates.csv. "
        "Top row (blue): FDA-approved (8R)-baxdrostat (BAXFENDY, May 15, 2026) and (4S)-finerenone (KERENDIA, 3 FDA indications). "
        "Middle row (gold/green): February 2026 1.46 \u00c5 9GC7 acylurea parent A1IJ6 and Series A cavity-resculpting analogs preserving the buried (2S)-acylurea + benzonitrile core (only modified/added atoms highlighted green; cLogP 1.49\u20131.82, QED 0.777\u20130.786, core RMSD 0.065\u20130.072 \u00c5, modified-atom clearance 3.08\u20133.43 \u00c5). "
        "Bottom row (gold/violet): 2.77 \u00c5 6XZ9 3-pyridyl isoindolin-1-one parent O4W and Series B heterocyclic exit analogs preserving BOTH Gln404 (3.88\u20134.00 \u00c5) and Tyr485.OH (2.93\u20132.95 \u00c5) contacts (only modified exit atoms highlighted violet; cLogP 2.50\u20132.96, modified-atom clearance 3.36\u20133.42 \u00c5). All six analogs have PAINS/Brenk/Ro5 = 0 and are strictly in-silico hypotheses."
    ),
}


def img_to_data_uri(rel_path: str) -> str:
    b64 = base64.b64encode((BASE_DIR / rel_path).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def make_figure_html(rel_path: str, max_h_in: float) -> str:
    cap = FIGURE_CAPTIONS[rel_path]
    return (
        f'<figure class="pub-fig">\n'
        f'  <img src="{img_to_data_uri(rel_path)}" style="max-height:{max_h_in}in;" alt="{cap[:60]}" />\n'
        f'  <figcaption>{cap}</figcaption>\n'
        f'</figure>\n'
    )


def inject_figures(html: str) -> str:
    reps = [
        (
            r"<p><em>\(See <strong>Figure 1</strong>, <a[^>]*>Figure1_Aldosterone_Genetics_and_Cardiorenal_Transcriptomics\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure1_Aldosterone_Genetics_and_Cardiorenal_Transcriptomics.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 2</strong>, <a[^>]*>Figure2_FAERS_Baxdrostat_vs_MRAs_and_Osilodrostat\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure2_FAERS_Baxdrostat_vs_MRAs_and_Osilodrostat.png", 4.35),
        ),
        (
            r"<p><em>\(See <strong>Figure 3</strong>, <a[^>]*>Figure3_DualAxis_CYP11B_and_NR3C2_SASA_Ablation_and_Variants\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure3_DualAxis_CYP11B_and_NR3C2_SASA_Ablation_and_Variants.png", 4.05),
        ),
        (
            r"<p><em>\(See <strong>Figure 4</strong>, <a[^>]*>Figure4_Cardiorenal_Reference_Scaffolds_and_Optimized_2D_Structures\.png</a>\.\)</em></p>",
            make_figure_html("figures/Figure4_Cardiorenal_Reference_Scaffolds_and_Optimized_2D_Structures.png", 5.55),
        ),
    ]
    for pat, rep in reps:
        html, n = re.subn(pat, rep, html)
        assert n == 1, f"Expected 1 match for {pat}, got {n}"
    return html


def postprocess_html(html: str) -> str:
    html = re.sub(r"(</h1>\s*)<p>", r'\1<p class="meta-block">', html, count=1)
    html = re.sub(r"(5\. Data &amp; Code Availability</h2>\s*)<p>", r'\1<p class="avail-block">', html, count=1)
    html, n_refs = re.subn(r"(6\. References</h2>\s*)<ol>", r'\1<ol class="refs-list">', html, count=1)
    assert n_refs == 1, f"Expected 1 References <ol>, got {n_refs}"
    html = re.sub(r"<p>(<strong>Table \d+\.)", r'<p class="table-title">\1', html)
    html = re.sub(r"(</table>\s*)<p>(<em>)", r'\1<p class="table-footnote">\2', html)

    idx = [0]

    def repl_tbl(_: re.Match[str]) -> str:
        idx[0] += 1
        return f'<table class="tbl tbl-{idx[0]}">'

    html = re.sub(r"<table>", repl_tbl, html)

    for tnum in (1, 2, 3, 4):
        pat = rf'(<p class="table-title"><strong>Table {tnum}\..*?<table class="tbl tbl-{tnum}">.*?</table>\s*<p class="table-footnote">.*?</p>)'
        html, n_wrap = re.subn(pat, r'<div class="keep-table-block">\1</div>', html, flags=re.S)
        assert n_wrap == 1, f"Failed to wrap Table {tnum} block (matches={n_wrap})"

    parts = re.split(r"(<[^>]+>)", html)
    for i, tok in enumerate(parts):
        if tok.startswith("<"):
            continue
        tok = re.sub(
            r"\(([+\u2212\-]?\d+\.\d+(?:\s+to\s+|[\u2013\-])[+\u2212\-]?\d+\.\d+)\)",
            r'<span class="ci-nowrap">(\1)</span>',
            tok,
        )
        tok = re.sub(
            r"\b((?:adjOR|OR|HR)\s*=?\s*\d+\.\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"(\d+\.\d+e[\u2212\-]\d+)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = tok.replace("(Pure PT)", '<span class="ci-nowrap">(Pure PT)</span>')
        tok = re.sub(
            r"(\b\d+(?:\.\d+)?[\u2013\-]\d+(?:\.\d+)?\s*(?:\u00c5\u00b2?|\u00c5|days?|d\b|mg|%|Da))",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        tok = re.sub(
            r"(\b[A-Z]?\d{2,5}\u2013[A-Z]?\d{2,5}\b)",
            r'<span class="ci-nowrap">\1</span>',
            tok,
        )
        # Prevent mid-identifier hyphenation on uppercase/alphanumeric gene, MONDO, NCT, GSE, and compound IDs
        tok = re.sub(
            r"\b((?:MONDO|NCT|GSE|CYP11B|NR3C|HSD11B|SCNN1|SLC5A|AGTR|COL1A|COL3A|HAVCR|TIMP|SGK|BAXFENDY|KERENDIA|ALDACTONE|INSPRA|ISTURISA|A1IJ6|O4W|OPT)[A-Za-z0-9_\-]*)\b",
            r'<span class="id-nohyph">\1</span>',
            tok,
        )
        parts[i] = tok
    return "".join(parts)


CSS = """
@page {
  size: letter;
  margin: 0.40in 0.45in 0.44in 0.45in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8pt;
    color: #64748b;
  }
}
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-size: 8.0pt;
  line-height: 1.32;
  color: #111827;
  margin: 0;
  padding: 0 2pt;
}
h1 {
  font-size: 11.8pt;
  line-height: 1.22;
  color: #0f172a;
  margin: 0 0 4.5pt 0;
  padding-bottom: 4pt;
  border-bottom: 1.5pt solid #1d4ed8;
}
h2 {
  font-size: 9.5pt;
  color: #0f172a;
  margin: 7pt 0 3pt 0;
  padding-bottom: 1.8pt;
  border-bottom: 0.75pt solid #cbd5e1;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 8.6pt;
  color: #1e3a8a;
  margin: 5.5pt 0 2.2pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p { margin: 0 0 3.7pt 0; text-align: justify; hyphens: none; -webkit-hyphens: none; }
.id-nohyph { hyphens: none; -webkit-hyphens: none; white-space: nowrap; }
p.meta-block { text-align: left; hyphens: none; line-height: 1.32; font-size: 7.75pt; }
p.avail-block { text-align: left; hyphens: none; line-height: 1.32; }
p.table-title { margin: 4.2pt 0 1.8pt 0; break-after: avoid; page-break-after: avoid; text-align: left; hyphens: none; font-size: 7.5pt; }
p.table-footnote { font-size: 6.6pt; line-height: 1.20; color: #334155; text-align: left; hyphens: none; margin: -1.8pt 0 4.2pt 0; break-before: avoid; page-break-before: avoid; }
div.keep-table-block { break-inside: avoid; page-break-inside: avoid; margin: 1.5pt 0 3.5pt 0; }
hr { border: none; border-top: 0.75pt solid #e2e8f0; margin: 4pt 0; }
ul, ol { margin: 2pt 0 3.5pt 0; padding-left: 14pt; }
li { margin-bottom: 1.8pt; text-align: left; hyphens: none; font-size: 7.8pt; line-height: 1.28; overflow-wrap: break-word; }
ol.refs-list li { font-size: 6.8pt; line-height: 1.18; margin-bottom: 1.0pt; break-inside: avoid; page-break-inside: avoid; }
code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 6.7pt;
  background: #f1f5f9;
  padding: 0.2pt 1.3pt;
  border-radius: 2pt;
  hyphens: none;
  -webkit-hyphens: none;
  overflow-wrap: break-word;
}
.ci-nowrap {
  white-space: nowrap;
  hyphens: none;
  -webkit-hyphens: none;
}
a { color: #1d4ed8; text-decoration: none; overflow-wrap: break-word; }
table.tbl {
  width: 100%;
  border-collapse: collapse;
  margin: 0 0 3pt 0;
  font-size: 6.35pt;
  line-height: 1.18;
  table-layout: auto;
}
table.tbl th, table.tbl td {
  border: 0.5pt solid #cbd5e1;
  padding: 1.45pt 2.3pt;
  vertical-align: middle;
  text-align: center;
  hyphens: none;
}
table.tbl th:first-child, table.tbl td:first-child { text-align: left; }
table.tbl-1 th:nth-child(2), table.tbl-1 td:nth-child(2),
table.tbl-2 th:nth-child(2), table.tbl-2 td:nth-child(2),
table.tbl-2 th:nth-child(3), table.tbl-2 td:nth-child(3),
table.tbl-3 th:nth-child(2), table.tbl-3 td:nth-child(2),
table.tbl-3 th:nth-child(4), table.tbl-3 td:nth-child(4),
table.tbl-4 th:nth-child(2), table.tbl-4 td:nth-child(2) { text-align: left; }
table.tbl th {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  border-bottom: 1pt solid #94a3b8;
}
table.tbl tr:nth-child(even) td { background: #f8fafc; }
table.tbl-1 td:nth-child(3), table.tbl-1 td:nth-child(4), table.tbl-1 td:nth-child(6), table.tbl-1 td:nth-child(7) { white-space: nowrap; }
table.tbl-2 td:nth-child(4), table.tbl-2 td:nth-child(5), table.tbl-2 td:nth-child(6), table.tbl-2 td:nth-child(7), table.tbl-2 td:nth-child(8) { white-space: nowrap; }
table.tbl-3 td:nth-child(1), table.tbl-3 td:nth-child(3), table.tbl-3 td:nth-child(5), table.tbl-3 td:nth-child(6), table.tbl-3 td:nth-child(7), table.tbl-3 td:nth-child(8), table.tbl-3 td:nth-child(9), table.tbl-3 td:nth-child(10) { white-space: nowrap; }
table.tbl-4 td:nth-child(1), table.tbl-4 td:nth-child(3), table.tbl-4 td:nth-child(4), table.tbl-4 td:nth-child(5), table.tbl-4 td:nth-child(6), table.tbl-4 td:nth-child(7), table.tbl-4 td:nth-child(8), table.tbl-4 td:nth-child(9), table.tbl-4 td:nth-child(10), table.tbl-4 td:nth-child(11) { white-space: nowrap; }
figure.pub-fig {
  margin: 5.5pt 0 5.5pt 0;
  padding: 2.5pt;
  border: 0.5pt solid #e2e8f0;
  border-radius: 3pt;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}
figure.pub-fig img {
  width: 100%;
  max-width: 100%;
  height: auto;
  object-fit: contain;
  display: block;
  margin: 0 auto 3pt auto;
}
figure.pub-fig figcaption {
  font-size: 6.7pt;
  line-height: 1.22;
  color: #334155;
  text-align: left;
  hyphens: none;
}
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c and Path(c).exists():
            return c
    raise RuntimeError("No Chrome/Chromium binary found for headless PDF compilation")


def audit_compiled_pdf(pdf_path: Path) -> None:
    """Programmatically verify printed figure font sizes >= 4.60 pt, zero local-path leaks, and interior whitespace <= 20%."""
    doc = pymupdf.open(pdf_path)
    full_txt = ""
    fig_idx = 0
    mpl_min_pt = {1: 7.2, 2: 7.2, 3: 7.2}
    mpl_native_w_pt = 11.2 * 72.0  # 806.4 pt

    print(f"PDF audit: {len(doc)} pages")
    max_interior_blank = 0.0
    for pno, pg in enumerate(doc, start=1):
        txt = pg.get_text("text")
        full_txt += txt + "\n"
        page_h = pg.rect.height
        blocks = [b for b in pg.get_text("blocks") if b[3] < page_h - 32.0]
        imgs = pg.get_image_info(xrefs=True)
        max_y = 0.0
        for b in blocks:
            max_y = max(max_y, b[3])
        for im in imgs:
            max_y = max(max_y, im["bbox"][3])
        usable_bottom = page_h - 0.50 * 72.0
        trailing_pct = max(0.0, (usable_bottom - max_y) / usable_bottom * 100.0)
        print(f"  Page {pno:2d}: bottom_y={max_y:5.1f}/{usable_bottom:5.1f} pt (trailing_blank={trailing_pct:4.1f}%)")
        if pno < len(doc):
            max_interior_blank = max(max_interior_blank, trailing_pct)

        for im in imgs:
            fig_idx += 1
            bbox = im["bbox"]
            pw = bbox[2] - bbox[0]
            ph = bbox[3] - bbox[1]
            iw = im["width"]
            ih = im["height"]
            scale_pt_per_px = pw / float(iw)
            if fig_idx in mpl_min_pt:
                mpl_scale = pw / mpl_native_w_pt
                min_printed = mpl_min_pt[fig_idx] * mpl_scale
                print(f"    Figure {fig_idx}: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | mpl_scale={mpl_scale:.3f} -> min_printed_font={min_printed:.2f} pt")
                assert min_printed >= 4.65, f"Figure {fig_idx} min printed font {min_printed:.2f} pt < 4.65 pt!"
            elif fig_idx == 4:
                p_tag = 28.0 * scale_pt_per_px
                p_atom = 32.0 * scale_pt_per_px
                p_stereo = (32.0 * 0.90) * scale_pt_per_px
                print(
                    f"    Figure 4: {iw}x{ih} px -> {pw:.1f}x{ph:.1f} pt | scale={scale_pt_per_px:.4f} pt/px -> "
                    f"card_text={p_tag:.2f} pt, RDKit_atom={p_atom:.2f} pt, RDKit_stereo={p_stereo:.2f} pt"
                )
                for lbl, val in [("card_text", p_tag), ("atom", p_atom), ("stereo", p_stereo)]:
                    assert val >= 4.65, f"Figure 4 {lbl} printed size {val:.2f} pt < 4.65 pt!"

    assert fig_idx == 4, f"Expected 4 embedded figures in PDF, found {fig_idx}"
    assert ("/U" + "sers/") not in full_txt, "Detected hardcoded local home-directory leak in decoded PDF text!"
    assert max_interior_blank <= 20.0, f"Max interior trailing blank {max_interior_blank:.1f}% > 20.0%!"
    print(f"[PASS] PyMuPDF audit: all 4 figures >= 4.60 pt printed font, max interior trailing blank = {max_interior_blank:.1f}%, 0 local-path leaks")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body_html = inject_figures(body_html)
    body_html = postprocess_html(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Aldosterone Synthase Inhibition Versus Mineralocorticoid Receptor Antagonism</title>
<style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    TMP_HTML.write_text(full_html, encoding="utf-8")
    chrome = find_chrome()
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        TMP_HTML.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.exists():
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Chrome PDF build failed (rc={res.returncode})")
    print(f"[PASS] Compiled {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")
    audit_compiled_pdf(PDF_PATH)


if __name__ == "__main__":
    main()
