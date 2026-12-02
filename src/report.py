"""Self-contained HTML report generation for downloadable screening results."""

from __future__ import annotations

import base64
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import CLASS_LABELS


def _encode_png_data_uri(image: np.ndarray | None) -> str | None:
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(arr).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_html_report(
    *,
    image_name: str,
    quality: dict,
    prediction: dict,
    original: np.ndarray | None = None,
    processed: np.ndarray | None = None,
    heatmap: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    language: str = "English",
    explanation: str = "",
) -> str:
    """Build a self-contained HTML report with prediction, referability, confidence, Grad-CAM, and explanation."""
    probabilities = np.asarray(prediction["probabilities"], dtype=float)
    predicted_grade = int(prediction["grade"])
    confidence = float(probabilities[predicted_grade])
    referable = prediction["binary_label"] == "Referable DR"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    prob_rows = []
    for grade, (label, prob) in enumerate(zip(CLASS_LABELS, probabilities)):
        pct = prob * 100.0
        marker = " <strong>(Predicted)</strong>" if grade == predicted_grade else ""
        row_class = " class='predicted'" if grade == predicted_grade else ""
        prob_rows.append(
            f"<tr{row_class}><td>Grade {grade} - {escape(label)}{marker}</td>"
            f"<td><div class='bar-track'><div class='bar-fill' style='width:{min(max(pct, 0.0), 100.0):.2f}%'></div></div></td>"
            f"<td class='num'>{pct:.1f}%</td></tr>"
        )

    image_cards = []
    for title, arr in [
        ("Grad-CAM Overlay", overlay),
        ("Grad-CAM Heatmap", heatmap),
        ("Preprocessed Fundus", processed),
        ("Original Fundus", original),
    ]:
        uri = _encode_png_data_uri(arr)
        if uri:
            image_cards.append(
                f"<figure><img src='{uri}' alt='{escape(title)}'><figcaption>{escape(title)}</figcaption></figure>"
            )

    images_html = (
        f"<div class='image-grid'>{''.join(image_cards)}</div>"
        if image_cards
        else "<p class='muted'>No Grad-CAM or fundus images were attached.</p>"
    )

    quality_metrics = []
    if quality.get("width") is not None:
        quality_metrics = [
            f"<span>Resolution: <b>{quality['width']} x {quality['height']} px</b></span>",
            f"<span>Blur detail: <b>{quality['blur_score']:.2f}</b></span>",
            f"<span>Brightness: <b>{quality['mean_brightness']:.2f}</b></span>",
            f"<span>Contrast: <b>{quality['contrast_std']:.2f}</b></span>",
            f"<span>Visible pixels: <b>{quality['non_dark_ratio']:.1%}</b></span>",
            f"<span>Retinal field: <b>{quality['retinal_field_ratio']:.1%}</b></span>",
        ]

    explanation_text = explanation.strip() or "No multilingual explanation generated yet."
    badge_class = "referable" if referable else "nonreferable"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI_DR Screening Report - {escape(image_name)}</title>
<style>
  @page {{ size: A4 portrait; margin: 8mm; }}
  * {{ -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
  body {{ font-family: "Nirmala UI", "Segoe UI", Inter, Arial, sans-serif; background:#FFFFFF; color:#172B4D; margin:0; padding:0; }}
  .container {{ max-width:960px; margin:0 auto; background:#FFFFFF; border:1px solid #D9E2EC; border-radius:14px; padding:16px 20px; }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; border-bottom:1px solid #E4ECF2; padding-bottom:10px; margin-bottom:12px; }}
  .title {{ margin:0; font-size:20px; color:#102A43; }}
  .subtitle {{ margin:3px 0 0; font-size:12px; color:#52606D; }}
  .badge {{ padding:5px 11px; border-radius:999px; font-size:11px; font-weight:700; text-transform:uppercase; white-space:nowrap; }}
  .badge.referable {{ background:#FEF2F2; color:#B42318; border:1px solid #FECDCA; }}
  .badge.nonreferable {{ background:#ECFDF3; color:#067647; border:1px solid #ABEFC6; }}
  .grid {{ display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:10px; margin-bottom:12px; }}
  .stat {{ background:#F8FAFC; border:1px solid #E4ECF2; border-radius:8px; padding:9px 10px; }}
  .stat span {{ display:block; font-size:10px; color:#52606D; text-transform:uppercase; margin-bottom:3px; }}
  .stat b {{ font-size:13px; color:#102A43; }}
  h2 {{ font-size:14px; margin:12px 0 6px; color:#102A43; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  td {{ padding:5px 8px; border-bottom:1px solid #EEF2F6; }}
  tr.predicted {{ background:#F0F7F8; }}
  td.num {{ text-align:right; font-weight:600; width:64px; }}
  .bar-track {{ width:100%; height:8px; background:#E6EDF3; border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:#0B7A82; border-radius:999px; }}
  .quality-box {{ display:flex; flex-wrap:wrap; gap:8px 14px; background:#F8FAFC; border:1px solid #E4ECF2; border-radius:8px; padding:9px 12px; font-size:12px; }}
  .image-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; }}
  figure {{ margin:0; background:#F8FAFC; border:1px solid #E4ECF2; border-radius:8px; padding:8px; text-align:center; break-inside:avoid; page-break-inside:avoid; }}
  figure img {{ max-width:100%; max-height:155px; width:auto; height:auto; object-fit:contain; border-radius:6px; display:block; margin:0 auto 5px; }}
  figcaption {{ font-size:12px; font-weight:600; color:#334E68; }}
  .explanation {{ background:#F8FAFC; border:1px solid #E4ECF2; border-radius:8px; padding:10px 12px; font-size:12.5px; line-height:1.45; }}
  .muted {{ color:#627D98; font-size:12px; }}
  .disclaimer {{ margin-top:12px; padding-top:10px; border-top:1px solid #E4ECF2; font-size:11px; color:#627D98; }}
  @media print {{
    body {{ background:#FFFFFF; }}
    .container {{ max-width:100%; border:none; border-radius:0; padding:0; }}
  }}
  @media (max-width:700px) {{ .grid, .image-grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 class="title">AI_DR Screening Result Report</h1>
        <p class="subtitle">Image: <b>{escape(image_name)}</b> &bull; Generated: {escape(timestamp)}</p>
      </div>
      <span class="badge {badge_class}">{escape(prediction['binary_label'])}</span>
    </div>

    <div class="grid">
      <div class="stat"><span>Prediction</span><b>Grade {predicted_grade} - {escape(prediction['grade_label'])}</b></div>
      <div class="stat"><span>Confidence</span><b>{confidence:.1%}</b></div>
      <div class="stat"><span>Referability</span><b>{escape(prediction['binary_label'])}</b></div>
      <div class="stat"><span>Referable Probability (2-4)</span><b>{prediction['referable_probability']:.1%} (Threshold {prediction['binary_threshold']:.0%})</b></div>
    </div>

    <h2>DR Severity Probability Distribution</h2>
    <table>
      <tbody>
        {''.join(prob_rows)}
      </tbody>
    </table>

    <h2>Image Quality Assessment ({escape(str(quality.get('status', 'UNKNOWN')))})</h2>
    <div class="quality-box">
      {''.join(quality_metrics) if quality_metrics else '<span>No quality metrics available.</span>'}
    </div>

    <h2>Grad-CAM &amp; Fundus Visualizations</h2>
    {images_html}

    <h2>Multilingual Explanation ({escape(language)})</h2>
    <div class="explanation">{escape(explanation_text)}</div>

    <p class="disclaimer">
      <strong>Research-use disclaimer:</strong> This report was generated by an academic research prototype (ResNet50) and is not clinically validated. It must not be used as a substitute for professional ophthalmic examination or diagnosis.
    </p>
  </div>
</body>
</html>
"""


def save_html_report(
    *,
    image_name: str,
    quality: dict,
    prediction: dict,
    original: np.ndarray | None = None,
    processed: np.ndarray | None = None,
    heatmap: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    language: str = "English",
    explanation: str = "",
    output_dir: str | Path | None = None,
) -> str:
    """Write the HTML screening report to a file and return its path."""
    html_content = build_html_report(
        image_name=image_name,
        quality=quality,
        prediction=prediction,
        original=original,
        processed=processed,
        heatmap=heatmap,
        overlay=overlay,
        language=language,
        explanation=explanation,
    )
    target_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".html",
        prefix="ai_dr_report_",
        dir=target_dir,
        delete=False,
    ) as handle:
        handle.write(html_content)
        return handle.name


def _find_headless_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _save_pillow_pdf_fallback(
    *,
    pdf_path: Path,
    image_name: str,
    quality: dict,
    prediction: dict,
    original: np.ndarray | None,
    processed: np.ndarray | None,
    heatmap: np.ndarray | None,
    overlay: np.ndarray | None,
    language: str,
    explanation: str,
) -> None:
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)
    font_path = Path(r"C:\Windows\Fonts\Nirmala.ttc")
    if font_path.is_file():
        title_font = ImageFont.truetype(str(font_path), 32)
        head_font = ImageFont.truetype(str(font_path), 22)
        body_font = ImageFont.truetype(str(font_path), 18)
    else:
        title_font = head_font = body_font = ImageFont.load_default()

    grade = int(prediction["grade"])
    confidence = float(prediction["probabilities"][grade])
    y = 48
    draw.text((56, y), "AI_DR Screening Result Report", fill="#102A43", font=title_font)
    y += 48
    draw.text((56, y), f"Image: {image_name}   |   Quality: {quality.get('status', 'UNKNOWN')}", fill="#52606D", font=body_font)
    y += 40
    draw.text((56, y), f"Prediction: Grade {grade} - {prediction['grade_label']} ({confidence:.1%} confidence)", fill="#172B4D", font=head_font)
    y += 32
    draw.text((56, y), f"Referability: {prediction['binary_label']} (Grades 2-4 prob: {prediction['referable_probability']:.1%})", fill="#172B4D", font=head_font)
    y += 42

    y += 8
    thumbs = [
        ("Grad-CAM Overlay", overlay),
        ("Grad-CAM Heatmap", heatmap),
        ("Preprocessed", processed),
        ("Original", original),
    ]
    x_positions = [56, 640, 56, 640]
    y_positions = [y, y, y + 360, y + 360]
    placed_any = False
    for (label, arr), x_pos, y_pos in zip(thumbs, x_positions, y_positions):
        if arr is None:
            continue
        placed_any = True
        pil_img = ImageOps.contain(
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)),
            (520, 300),
        )
        offset_x = x_pos + (520 - pil_img.width) // 2
        offset_y = y_pos + (300 - pil_img.height) // 2
        page.paste(pil_img, (offset_x, offset_y))
        draw.text((x_pos, y_pos + 306), label, fill="#334E68", font=body_font)
    if placed_any:
        y += 730

    draw.text((56, y), f"Multilingual Explanation ({language}):", fill="#102A43", font=head_font)
    y += 32
    text = (explanation or "No multilingual explanation generated yet.").strip()
    for line in textwrap.wrap(text, width=95):
        if y > 1690:
            break
        draw.text((56, y), line, fill="#172B4D", font=body_font)
        y += 26

    page.save(pdf_path, "PDF", resolution=150.0)


def save_pdf_report(
    *,
    image_name: str,
    quality: dict,
    prediction: dict,
    original: np.ndarray | None = None,
    processed: np.ndarray | None = None,
    heatmap: np.ndarray | None = None,
    overlay: np.ndarray | None = None,
    language: str = "English",
    explanation: str = "",
    output_dir: str | Path | None = None,
) -> str:
    """Write the screening report as a PDF file and return its path."""
    target_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir())
    target_dir.mkdir(parents=True, exist_ok=True)
    html_path = Path(
        save_html_report(
            image_name=image_name,
            quality=quality,
            prediction=prediction,
            original=original,
            processed=processed,
            heatmap=heatmap,
            overlay=overlay,
            language=language,
            explanation=explanation,
            output_dir=target_dir,
        )
    )
    pdf_path = html_path.with_suffix(".pdf")
    browser = _find_headless_browser()
    try:
        if browser:
            cmd = [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.resolve().as_uri(),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 0:
                return str(pdf_path)
    except Exception:
        pass
    finally:
        html_path.unlink(missing_ok=True)

    _save_pillow_pdf_fallback(
        pdf_path=pdf_path,
        image_name=image_name,
        quality=quality,
        prediction=prediction,
        original=original,
        processed=processed,
        heatmap=heatmap,
        overlay=overlay,
        language=language,
        explanation=explanation,
    )
    return str(pdf_path)
