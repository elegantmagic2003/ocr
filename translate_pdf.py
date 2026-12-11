from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf as fitz
import torch
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "opus-mt-en-vi"
TESSERACT_EXE = ROOT / "tesseract" / "build" / "bin" / "tesseract.exe"
TESSDATA_DIR = ROOT / "tesseract-deps" / "share" / "tessdata"
LEPTONICA_BIN = ROOT / "tesseract-deps" / "Library" / "bin"
FONT_REGULAR = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def get_chunks(text: str, tokenizer, limit: int = 400) -> list[str]:
    """Split text at sentence boundaries, splitting only unusually long sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    chunks: list[str] = []
    pending = [sentence.strip() for sentence in sentences if sentence.strip()]
    merged: list[str] = []
    index = 0
    while index < len(pending):
        sentence = pending[index]
        if re.fullmatch(r"\d+[.)]?", sentence) and index + 1 < len(pending):
            sentence = f"{sentence} {pending[index + 1]}"
            index += 1
        merged.append(sentence)
        index += 1

    for sentence in merged:
        words = sentence.split()
        piece = ""
        for word in words:
            candidate = f"{piece} {word}".strip()
            if piece and len(tokenizer.encode(candidate, add_special_tokens=True)) > limit:
                chunks.append(piece)
                piece = word
            else:
                piece = candidate
        if piece:
            chunks.append(piece)
    return chunks


def extract_page_text(page, tess_cmd: str | None, tessdata_dir: Path) -> str:
    text = page.get_text("text").strip()
    visible_chars = len(re.sub(r"\W", "", text, flags=re.UNICODE))
    if visible_chars >= 25:
        return text
    if tess_cmd is None:
        return text

    with tempfile.TemporaryDirectory(prefix="pdf_ocr_") as temp_dir:
        image_path = Path(temp_dir) / "page.png"
        page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(image_path)
        env = os.environ.copy()
        env["TESSDATA_PREFIX"] = str(tessdata_dir)
        env["PATH"] = str(LEPTONICA_BIN) + os.pathsep + env.get("PATH", "")
        result = subprocess.run(
            [
                tess_cmd, str(image_path), "stdout", "-l", "eng", "--psm", "3",
                "--tessdata-dir", str(tessdata_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        if result.returncode != 0:
            message = result.stderr.strip() or "Tesseract OCR failed"
            raise RuntimeError(message)
        return result.stdout.strip() or text


def translate(text: str, tokenizer, model) -> str:
    chunks = get_chunks(text, tokenizer)
    translated: list[str] = []
    for offset in range(0, len(chunks), 4):
        # OPUS-MT requires a target tag for each sentence. Batch independent
        # sentences together to keep inference efficient without joining them.
        batch = [f">>vie<< {chunk}" for chunk in chunks[offset : offset + 4]]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=448)
        max_new_tokens = min(448, max(96, int(inputs["input_ids"].shape[1] * 1.5) + 32))
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=4)
        translated.extend(text.strip() for text in tokenizer.batch_decode(output, skip_special_tokens=True))
    return " ".join(part for part in translated if part)


def make_pdf(pages: list[str], output_path: Path, title: str) -> None:
    pdfmetrics.registerFont(TTFont("Arial", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("Arial-Bold", str(FONT_BOLD)))

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocumentTitle", parent=styles["Title"], fontName="Arial-Bold",
        fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=18,
    )
    page_style = ParagraphStyle(
        "PageHeading", parent=styles["Heading2"], fontName="Arial-Bold",
        fontSize=11, leading=15, spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "VietnameseBody", parent=styles["BodyText"], fontName="Arial",
        fontSize=10.5, leading=15, spaceAfter=8,
    )

    story = [Paragraph(escape(title), title_style)]
    for page_number, page_text in enumerate(pages, start=1):
        if page_number > 1:
            story.append(PageBreak())
        story.append(Paragraph(f"Trang nguồn {page_number}", page_style))
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        if not paragraphs and page_text.strip():
            paragraphs = [page_text.strip()]
        if not paragraphs:
            paragraphs = ["Không nhận diện được văn bản trên trang này."]
        for paragraph in paragraphs:
            normalized = re.sub(r"\s+", " ", paragraph).strip()
            story.append(Paragraph(escape(normalized), body_style))
            story.append(Spacer(1, 2 * mm))

    document = SimpleDocTemplate(
        str(output_path), pagesize=A4, rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm, title=title,
    )
    document.build(story)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate an English PDF to Vietnamese and write a new, cleanly typeset PDF."
    )
    parser.add_argument("input_pdf", type=Path, help="Path to the source PDF")
    parser.add_argument("-o", "--output", type=Path, help="Output PDF path (defaults to <name>_vi.pdf)")
    parser.add_argument("--no-ocr", action="store_true", help="Do not OCR scanned pages")
    args = parser.parse_args()

    source = args.input_pdf.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Input PDF not found: {source}")
    output = (args.output or source.with_name(f"{source.stem}_vi.pdf")).expanduser().resolve()
    if source == output:
        parser.error("Output path must be different from the input PDF")
    if not MODEL_DIR.is_dir():
        parser.error(f"Model files not found: {MODEL_DIR}")
    if not FONT_REGULAR.is_file() or not FONT_BOLD.is_file():
        parser.error("Arial fonts were not found in C:\\Windows\\Fonts")

    tess_cmd = None
    if not args.no_ocr:
        if TESSERACT_EXE.is_file() and (TESSDATA_DIR / "eng.traineddata").is_file():
            tess_cmd = str(TESSERACT_EXE)
        else:
            tess_cmd = shutil.which("tesseract")
        if tess_cmd is None:
            parser.error("Tesseract OCR is unavailable. Build tesseract or pass --no-ocr for text PDFs.")

    print("Loading English-to-Vietnamese model…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR, local_files_only=True)
    # The checkpoint ships with max_length=512; this script controls output
    # length with max_new_tokens instead, so clear the competing setting.
    model.generation_config.max_length = None
    model.eval()

    translated_pages: list[str] = []
    with fitz.open(source) as pdf:
        for index, page in enumerate(pdf, start=1):
            print(f"Page {index}/{pdf.page_count}: extracting and translating", flush=True)
            source_text = extract_page_text(page, tess_cmd, TESSDATA_DIR)
            if not source_text:
                translated_pages.append("")
                continue
            translated_pages.append(translate(source_text, tokenizer, model))

    output.parent.mkdir(parents=True, exist_ok=True)
    make_pdf(translated_pages, output, f"Bản dịch tiếng Việt: {source.stem}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
