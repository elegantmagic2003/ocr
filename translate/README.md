# PDF translation

1. Copy one or more English PDF files into `input`.
2. From the repository root, run `.\translate\run.bat` in PowerShell, or double-click `translate\run.bat`.
3. Find translated files in `output`; each name ends in `_vi.pdf`.

The local OPUS-MT English-to-Vietnamese model is used. Scanned pages are OCR'd with Tesseract. Output is reflowed text and does not preserve source images, tables, or page layout.
