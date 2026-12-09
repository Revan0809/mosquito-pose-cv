"""Generate a concise 2-page PDF summary of the Mosquito CV project."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_summary_pdf(output_pdf: Path) -> None:
    """Create a clean, concise 2-page project summary PDF."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=17,
        leading=21,
        spaceAfter=4,
        textColor=colors.HexColor("#1a365d"),
    )
    sub_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#2b6cb0"),
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        spaceAfter=4,
    )

    story = []

    # Header
    story.append(Paragraph("Mosquito Computer Vision Project — Summary Report", title_style))
    story.append(
        Paragraph(
            "Repository: https://github.com/Revan0809/mosquito-pose-cv &nbsp;|&nbsp; Tests: 20/20 passed",
            sub_style,
        )
    )

    # 1. Dataset Used
    story.append(Paragraph("1. Dataset Used", h2_style))
    story.append(
        Paragraph(
            "We downloaded a balanced subset of <b>140 real mosquito images</b> (35 per species) from "
            "<b>iloncka/mosquito-species-detection-dataset</b> (Culicidaelab, Hugging Face, CC-BY-SA-4.0). "
            "All 140 images are readable 3-channel JPGs (resolutions 125x91 to 4608x2304). "
            "70 images (<i>Culiseta_annulata</i> and <i>Aedes_cinereus</i>) include bounding boxes; "
            "the dataset contains no videos and no 4-keypoint anatomical pose labels.",
            body_style,
        )
    )

    ds_table = Table(
        [
            ["Species", "Images", "Notes"],
            ["Culiseta_annulata", "35", "Includes bounding boxes (37 boxes)"],
            ["Aedes_cinereus", "35", "Includes bounding boxes (42 boxes)"],
            ["aedes_albopictus", "35", "No bounding boxes in source"],
            ["aedes_aegypti", "35", "Lab white-paper shots; no bounding boxes"],
        ],
        colWidths=[5.5 * cm, 2.5 * cm, 9.2 * cm],
    )
    ds_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(ds_table)
    story.append(Spacer(1, 6))

    # 2. What We Built & Ran
    story.append(Paragraph("2. Pipeline Stages Completed", h2_style))
    stages = [
        "<b>Stage 1 — Inspection:</b> Created project structure and <i>inspect_dataset.py</i>; verified 140 images (0 corrupt) and saved a 9-image sample grid (<i>outputs/samples.png</i>).",
        "<b>Stage 2 — Preprocessing:</b> Built configurable OpenCV pipeline (<i>preprocess.py</i>) with letterbox resize (640x640), bilateral denoising, LAB CLAHE, RGB/HSV/Gray tests, Otsu thresholding, and Canny edges. Resize, bilateral denoising, CLAHE, and RGB/HSV improved clarity; Otsu and Canny struggled on cluttered field backgrounds.",
        "<b>Stage 3 — Annotation Prep:</b> Created CVAT skeleton and DeepLabCut configs plus labeling guidelines for 4 keypoints (<i>Head Center, Thorax Center, Abdomen Base, Abdomen Tip</i>), and wrote <i>convert_annotations.py</i> to convert/validate exports.",
        "<b>Stage 4 — Pose Setup:</b> Built 80/20 split generator (<i>prepare_pose_dataset.py</i>), YOLO Pose training script (<i>train_yolo_pose.py</i>), Colab/Kaggle GPU notebook, and DeepLabCut setup check (<i>setup_deeplabcut.py</i>).",
        "<b>Stage 5 — Tracking & Features:</b> Implemented Lucas-Kanade optical flow + CSRT video tracking (<i>track_and_extract.py</i>) and geometric feature extraction (<i>features.py</i>). Skipped on dataset since 0 videos were present.",
        "<b>Stage 6 — ML & PCA Evaluation:</b> Extracted 41 uniform OpenCV color, texture, edge, and contour features across all 140 images (<i>extract_image_features.py</i>) and ran PCA, Random Forest, and SVM (<i>evaluate_and_ml.py</i>). Pose PCK/OKS was skipped because no real keypoint labels exist (no fake labels generated).",
    ]
    for item in stages:
        story.append(Paragraph(f"• {item}", body_style))

    # 3. Key Results
    story.append(Paragraph("3. Key ML & PCA Results (112 Train / 28 Test)", h2_style))
    res_table = Table(
        [
            ["Method", "Metric / Result"],
            ["PCA (2 Components)", "PC1 = 26.09% variance, PC2 = 14.75% (40.83% total)"],
            ["Random Forest (200 trees)", "Accuracy = 67.86% | Macro F1 = 0.6729 | Weighted F1 = 0.6729"],
            ["SVM (RBF Kernel)", "Accuracy = 60.71% | Macro F1 = 0.6027 | Weighted F1 = 0.6027"],
        ],
        colWidths=[5.5 * cm, 11.7 * cm],
    )
    res_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(res_table)

    # Page 2: Visual Summary
    story.append(PageBreak())
    story.append(Paragraph("Visual Summary", h2_style))

    samples_img = Path("outputs/samples.png")
    pca_img = Path("outputs/evaluation/pca_projection.png")
    cm_img = Path("outputs/evaluation/confusion_matrices.png")

    if samples_img.exists():
        story.append(Paragraph("Sample Mosquito Images (Stage 1)", body_style))
        story.append(Image(str(samples_img), width=10.5 * cm, height=10.5 * cm))
        story.append(Spacer(1, 8))

    if pca_img.exists() and cm_img.exists():
        story.append(Paragraph("PCA Projection & Classifier Confusion Matrices (Stage 6)", body_style))
        img_row = Table(
            [[
                Image(str(pca_img), width=7.5 * cm, height=5.8 * cm),
                Image(str(cm_img), width=9.7 * cm, height=4.4 * cm),
            ]],
            colWidths=[7.7 * cm, 9.9 * cm],
        )
        img_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(img_row)

    doc.build(story)


if __name__ == "__main__":
    out = Path("outputs/Mosquito_CV_Summary.pdf")
    build_summary_pdf(out)
    print(f"Created {out} ({out.stat().st_size} bytes)")
