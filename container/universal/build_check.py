"""Build-time check: OCR a page with printed text so both ONNX models are downloaded into the image."""
from PIL import Image, ImageDraw, ImageFont

from universal.extract import ocr_onnx
import app  # noqa: F401  (the handler imports cleanly)

img = Image.new("RGB", (1200, 300), "white")
ImageDraw.Draw(img).text((40, 100), "TOTAL DUE 1 230.00", fill="black", font=ImageFont.load_default(size=60))
rows = ocr_onnx(img)["rows"]
assert any("230" in r["text"] for r in rows), rows
print("models OK:", [r["text"] for r in rows])
