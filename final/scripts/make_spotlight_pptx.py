"""Build a clean, plain-white 16:9 Google-Slides-importable .pptx for the 4-minute ECE 4424 spotlight.

Includes native editable tables for dataset configuration, 3-way test results, and rectangular-orientation PCA survival.
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path("/home/niudaniu/Documents/machine_learning/projects/capstone")
FIG = ROOT / "final/figures"
OUT = ROOT / "final/spotlight_slides.pptx"

DARK = RGBColor(0x1B, 0x1F, 0x23)
MUTED = RGBColor(0x55, 0x5E, 0x67)
ACCENT = RGBColor(0x12, 0x80, 0x6A)
HDR_BG = RGBColor(0xE6, 0xF0, 0xEC)
ALT_BG = RGBColor(0xF7, 0xF9, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def add_title(slide, title, subtitle=None, size=23):
    box = slide.shapes.add_textbox(Inches(0.50), Inches(0.24), Inches(12.3), Inches(0.70))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = "Arial"
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = DARK
    if subtitle:
        p2 = tf.add_paragraph()
        p2.space_before = Pt(2)
        r2 = p2.add_run()
        r2.text = subtitle
        r2.font.name = "Arial"
        r2.font.size = Pt(11.5)
        r2.font.color.rgb = MUTED


def add_bullets(slide, left, top, width, height, items, font_size=14, space_after=6):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.13
        r_b = p.add_run()
        r_b.text = "• "
        r_b.font.name = "Arial"
        r_b.font.size = Pt(font_size)
        r_b.font.bold = True
        r_b.font.color.rgb = ACCENT
        if lead:
            r_l = p.add_run()
            r_l.text = lead + " "
            r_l.font.name = "Arial"
            r_l.font.size = Pt(font_size)
            r_l.font.bold = True
            r_l.font.color.rgb = DARK
        r_t = p.add_run()
        r_t.text = body
        r_t.font.name = "Arial"
        r_t.font.size = Pt(font_size)
        r_t.font.color.rgb = DARK


def add_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=11.5):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        for ci, cw in enumerate(col_widths):
            table.columns[ci].width = Inches(cw)
    for ci, h in enumerate(headers):
        cell = table.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HDR_BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.06)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = "Arial"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = DARK
    for ri, row in enumerate(rows):
        bg = ALT_BG if ri % 2 == 1 else WHITE
        for ci, val in enumerate(row):
            cell = table.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Arial"
            r.font.size = Pt(font_size)
            r.font.bold = (ci == 0)
            r.font.color.rgb = DARK
    return table


def add_image_fit(slide, img_path, left, top, max_w, max_h, caption=None):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = w / aspect
    else:
        h = max_h
        w = h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    if caption:
        cbox = slide.shapes.add_textbox(Inches(left), Inches(y + h + 0.04), Inches(max_w), Inches(0.30))
        ctf = cbox.text_frame
        ctf.word_wrap = True
        ctf.margin_left = ctf.margin_right = ctf.margin_top = ctf.margin_bottom = 0
        cp = ctf.paragraphs[0]
        cp.alignment = PP_ALIGN.CENTER
        cr = cp.add_run()
        cr.text = caption
        cr.font.name = "Arial"
        cr.font.size = Pt(10.5)
        cr.font.color.rgb = MUTED


def add_footer(slide, page_num):
    box = slide.shapes.add_textbox(Inches(0.50), Inches(7.14), Inches(12.3), Inches(0.26))
    tf = box.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = f"ECE 4424 Capstone Spotlight  |  Haoxuan Yang  |  {page_num} / 6"
    r.font.name = "Arial"
    r.font.size = Pt(10)
    r.font.color.rgb = MUTED


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Problem, Motivation, and Final Thesis ---
    s1 = prs.slides.add_slide(blank)
    add_title(
        s1,
        "Laser-Scattering vs. Visual Anomaly Detection for Gear-Tooth Impact Damage",
        "Haoxuan Yang  ·  ECE 4424 Capstone Spotlight",
        size=21,
    )
    add_bullets(
        s1, 0.50, 1.25, 7.30, 5.65,
        [
            ("Problem:", "Small gear-tooth impact dents (0.10–0.20 mm) are hard to catch manually with a magnifying glass and rod; our goal is flagging suspect teeth for technician review (ASTM E2862-23)."),
            ("Industry baseline (PatchCore):", "Popular because it trains on healthy parts only, but direct cameras read appearance—making it sensitive to lighting drift, oil stains, and oxidation."),
            ("Alternative (LISA):", "A laser line hits one tooth while a collector lens maps reflection angles onto a screen, sensing surface geometry instead of raw pixel appearance."),
            ("Final thesis:", "In Mitsuba 3 simulation, high-res Visual PatchCore wins on clean scans (29/30 cavities, 0/17 FP), while LISA PCA + KNN beats applying PatchCore directly to laser screens (ROC-AUC 0.920 vs. 0.412) and stays invariant to illumination drift—but both fail on localized stains on curved teeth, and LISA breaks at ≥0.25° misalignment."),
        ],
        font_size=14.5, space_after=10,
    )
    add_image_fit(
        s1, ROOT / "impact.png",
        left=8.05, top=1.40, max_w=4.78, max_h=4.65,
        caption="Real gear-tooth edge impact damage and machining marks",
    )
    add_footer(s1, 1)

    # --- Slide 2: Dataset Config, Three-Way Setup & Why PCA-5 ---
    s2 = prs.slides.add_slide(blank)
    add_title(s2, "Dataset Configuration, 3-Way Setup, and Why PCA-5")
    add_table(
        s2, 0.50, 0.92, 12.33, 1.85,
        headers=["Split / Role", "Damaged Gears & Defects", "Healthy Teeth", "LISA Frames (0.1875°)", "Visual 512×512"],
        rows=[
            ["Train (healthy memory)", "None (healthy-only)", "35 healthy teeth", "1,920 (512×512 → 40×40)", "105 (35 teeth × 3)"],
            ["Validation (tuning / cutoff)", "40 cavities (Ø0.10–0.20 mm)", "18 held-out healthy teeth", "640 damaged + 987 healthy", "40 cav + 18 healthy"],
            ["Held-Out Test (used once)", "30 cavities (15×0.10, 15×0.20)", "17 held-out healthy teeth", "480 damaged + 933 healthy", "30 cav + 17 healthy"],
            ["Stress & Geometry Sets", "12 rect slots (0°/45°/90°)", "17 stained healthy (0.9 mm)", "192 rect + 274 stained", "17 stained healthy"],
        ],
        col_widths=[2.25, 3.25, 2.15, 2.55, 2.13],
        font_size=10.5,
    )
    add_bullets(
        s2, 0.50, 2.92, 12.33, 1.30,
        [
            ("Gear & sensors:", "44 mm, 35-tooth steel gear in Mitsuba 3 (GGX α=0.05 + machining marks). Visual PatchCore uses 512×512 direct views (12.9 µm/px, 22° LED) + WRN50-2; LISA-Screen PatchCore runs WRN50-2 on 128×128 collector screens."),
            ("LISA PCA + KNN (why PCA-5):", "2° angular bins (±40°) → total-light norm → sqrt → 2-frame avg → 5 healthy PCA components (98.2% var) + k=3 KNN. Suppresses per-frame speckle across 55 frames/tooth while tracking the smooth healthy sweep."),
        ],
        font_size=12.5, space_after=4,
    )
    add_image_fit(
        s2, FIG / "setup_schematic_report.png",
        left=0.50, top=4.30, max_w=4.15, max_h=2.50,
        caption="LISA optical layout (50 mm lens)",
    )
    add_image_fit(
        s2, FIG / "fig4a_pca5_basis_maps.png",
        left=4.85, top=4.30, max_w=7.95, max_h=2.50,
        caption="Five healthy PCA angular basis maps (98.2% variance)",
    )
    add_footer(s2, 2)

    # --- Slide 3: Clean Scan Results Table & Localized Staining ---
    s3 = prs.slides.add_slide(blank)
    add_title(s3, "Clean Test Results and Localized Surface Staining")
    add_table(
        s3, 0.50, 0.92, 12.33, 1.55,
        headers=["Method", "Decision ROC-AUC", "Val F1-cut (TP/FN/FP/TN)", "Val 0-FP cut (TP/FN/FP/TN)", "Ø0.20 / Ø0.10 (0-FP)", "Stained Healthy FP"],
        rows=[
            ["Visual PatchCore (512×512)", "0.973", "29 / 1 / 0 / 17 (F1 0.983)", "29 / 1 / 0 / 17 (F1 0.983)", "15/15  |  14/15", "17 / 17 (100%)"],
            ["LISA-Screen PatchCore (128)", "0.412", "29 / 1 / 17 / 0 (F1 0.763)", "8 / 22 / 0 / 17 (F1 0.421)", "8/15  |  0/15", "—"],
            ["LISA PCA + KNN (40×40)", "0.920", "26 / 4 / 3 / 14 (F1 0.881)", "26 / 4 / 3 / 14 (F1 0.881)", "15/15  |  11/15", "17 / 17 (100%)"],
        ],
        col_widths=[2.65, 1.40, 2.35, 2.35, 1.88, 1.70],
        font_size=10.5,
    )
    add_bullets(
        s3, 0.50, 2.58, 12.33, 0.95,
        [
            ("Takeaways:", "High-res Visual PatchCore wins clean (256×256 dropped to 16/30 TP at 0-FP). LISA-Screen PatchCore fails (AUC 0.412), proving physics-aligned PCA makes LISA work. Localized 0.9 mm stains trigger 17/17 FP on both—on a curved tooth, a local dark spot removes one angular band."),
        ],
        font_size=12.5, space_after=2,
    )
    add_image_fit(
        s3, FIG / "fig1_three_way_comparison.png",
        left=0.70, top=3.55, max_w=11.9, max_h=3.48,
    )
    add_footer(s3, 3)

    # --- Slide 4: Robustness Sweeps (Noise, Illumination, Misalignment) ---
    s4 = prs.slides.add_slide(blank)
    add_title(s4, "Robustness Sweeps: Illumination, Shot Noise, and Misalignment")
    add_bullets(
        s4, 0.50, 0.96, 12.33, 1.85,
        [
            ("Illumination drift (0.5×–1.5×):", "LISA stays 100% invariant (total-light norm); Visual PatchCore jumps to 17/17 FP at +25% brightness."),
            ("Photon shot noise (≤1M photons/frame):", "Both LISA and LISA-Screen PatchCore hit 17/17 FP because square-root scaling amplifies outer-bin noise across 55 frames/tooth."),
            ("Angular misalignment (≥0.25° shift):", "LISA hits 17/17 FP (AUC 0.931 → 0.265); per-frame peak centering fails too (AUC 0.920 → 0.114 due to flank double-peaks)."),
        ],
        font_size=13.5, space_after=6,
    )
    add_image_fit(
        s4, FIG / "fig2_robustness_sweeps.png",
        left=0.45, top=2.95, max_w=12.40, max_h=4.05,
    )
    add_footer(s4, 4)

    # --- Slide 5: Rectangular Damage Rotation & PCA-5 Compaction ---
    s5_rot = prs.slides.add_slide(blank)
    add_title(s5_rot, "Damage Geometry Rotation and What Survives PCA-5")
    add_bullets(
        s5_rot, 0.50, 0.92, 7.65, 1.85,
        [
            ("Rectangular slots at 0°, 45°, 90°:", "12 FreeCAD cuts (0.20×0.06 & 0.35×0.10 mm on crown & edge); LISA catches 11/12 (misses small 45° crown slot at 0.88× cutoff)."),
            ("Why rotation changes PCA-5 survival:", "0° slots scatter vertically into healthy PC1–PC3 (up to 62.9% retained); 45° and 90° slots scatter horizontally, orthogonal to healthy PCs, so 95–99% of their signal is discarded."),
        ],
        font_size=12.5, space_after=5,
    )
    add_table(
        s5_rot, 8.30, 0.92, 4.55, 1.65,
        headers=["Rect Angle", "Caught", "Med. Score/Cut", "PCA-5 Retained"],
        rows=[
            ["0° (parallel)", "4 / 4", "3.54×", "23.5% (max 62.9%)"],
            ["45°", "3 / 4", "2.26×", "3.0% (min 0.8%)"],
            ["90° (perp.)", "4 / 4", "2.80×", "4.3% (min 0.6%)"],
        ],
        col_widths=[1.15, 0.72, 1.18, 1.50],
        font_size=10,
    )
    add_image_fit(
        s5_rot, FIG / "fig3_rect_orientation_pca.png",
        left=0.45, top=2.85, max_w=7.75, max_h=4.15,
    )
    add_image_fit(
        s5_rot, FIG / "fig4b_pca5_decomposition.png",
        left=8.35, top=2.72, max_w=4.50, max_h=4.28,
    )
    add_footer(s5_rot, 5)

    # --- Slide 6: Limitations, Validity Boundary, and Class Connection ---
    s5 = prs.slides.add_slide(blank)
    add_title(s5, "Limitations, Validity Boundary, and Class-Survey Connection")
    add_bullets(
        s5, 0.50, 1.05, 6.25, 5.80,
        [
            ("Where the claim stops:", "Simulation-only on one gear geometry with fixed GGX roughness (α=0.05), zero mechanical wobble, and a small test set (30 cavities, 17 healthy teeth)."),
            ("Needed before deployment:", "Global per-revolution alignment calibration (not per-frame centering), multi-gear/roughness healthy memory, physical turntable scans, and technician review fallback."),
            ("Class-survey connection:", "When does a simple, physics-aligned 5-D model beat a large pretrained deep model? Neither wins everywhere—choice depends on which failure mode dominates (lighting drift vs. alignment vs. defect orientation)."),
            ("Sources:", "Mitsuba 3 (Jakob et al., 2022); PatchCore (Roth et al., CVPR 2022); ASTM E2862-23."),
        ],
        font_size=14, space_after=10,
    )
    add_image_fit(
        s5, FIG / "fig5_visual_heatmaps.png",
        left=6.95, top=1.15, max_w=5.88, max_h=5.60,
        caption="512×512 direct-view teeth & Visual PatchCore heatmaps (firing on both dents and the stain)",
    )
    add_footer(s5, 6)

    prs.save(str(OUT))
    print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
