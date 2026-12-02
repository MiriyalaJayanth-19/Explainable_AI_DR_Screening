from pathlib import Path
import re

import numpy as np

from src.report import build_html_report, save_html_report, save_pdf_report


def test_build_and_save_html_report(tmp_path: Path):
    prediction = {
        "grade": 2,
        "grade_label": "Moderate DR",
        "probabilities": np.asarray([0.05, 0.10, 0.60, 0.15, 0.10], dtype=float),
        "referable_probability": 0.85,
        "binary_label": "Referable DR",
        "binary_threshold": 0.5,
    }
    quality = {
        "status": "PASS",
        "width": 1024,
        "height": 768,
        "blur_score": 42.5,
        "mean_brightness": 95.2,
        "contrast_std": 34.1,
        "non_dark_ratio": 0.82,
        "retinal_field_ratio": 0.78,
    }
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    html = build_html_report(
        image_name="sample_fundus.png",
        quality=quality,
        prediction=prediction,
        original=img,
        processed=img,
        heatmap=img,
        overlay=img,
        language="Telugu",
        explanation="Sample multilingual explanation text.",
    )
    assert "Grade 2 - Moderate DR" in html
    assert "60.0%" in html
    assert "Referable DR" in html
    assert "85.0%" in html
    assert "data:image/png;base64," in html
    assert "Multilingual Explanation (Telugu)" in html
    assert "Sample multilingual explanation text." in html

    saved = Path(
        save_html_report(
            image_name="sample_fundus.png",
            quality=quality,
            prediction=prediction,
            heatmap=img,
            overlay=img,
            language="Hindi",
            explanation="Placeholder text.",
            output_dir=tmp_path,
        )
    )
    assert saved.is_file()
    assert saved.suffix == ".html"
    assert "Multilingual Explanation (Hindi)" in saved.read_text(encoding="utf-8")

    pdf_saved = Path(
        save_pdf_report(
            image_name="sample_fundus.png",
            quality=quality,
            prediction=prediction,
            original=img,
            processed=img,
            heatmap=img,
            overlay=img,
            language="Telugu",
            explanation="Sample Telugu explanation.",
            output_dir=tmp_path,
        )
    )
    pdf_bytes = pdf_saved.read_bytes()
    assert pdf_saved.is_file()
    assert pdf_saved.suffix == ".pdf"
    assert pdf_bytes.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page\b", pdf_bytes)) == 1
