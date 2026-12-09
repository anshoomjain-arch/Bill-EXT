# Universal pipeline image: any-format bill PDF -> PP-OCRv6 medium on ONNX Runtime (RapidOCR) -> Qwen3 32B.
# No PaddlePaddle: ~10x faster OCR on CPU and a much smaller image. Build from the repo root:
#   docker build -f container/universal/Dockerfile -t bill-ocr-universal .
# Rollback to PaddleOCR: container/universal/Dockerfile.paddle (and ocr_paddle in app.py).
FROM python:3.11.9-slim-bookworm

# libglib2.0-0: opencv-python-headless
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /var/task

RUN pip install --no-cache-dir rapidocr==3.10.1 onnxruntime==1.32.0 opencv-python-headless==5.1.0.95 \
        numpy==2.4.6 pillow==13.0.0 pyclipper==1.4.0 shapely==2.2.0 omegaconf==2.4.0 PyYAML==6.0.4 \
        pypdfium2==5.14.0 boto3==1.40.40 awslambdaric==4.1.0

# only the code the handler imports: never experiments/ (its out/ folder holds real bill OCR text)
COPY billocr/__init__.py billocr/extract.py billocr/
COPY pipeline2/ pipeline2/
COPY universal/ universal/
COPY container/universal/app.py .

ENV HOME=/tmp PYTHONUNBUFFERED=1

# download the PP-OCRv6 medium ONNX models now (Lambda's code folder is read-only): the page must contain text,
# because RapidOCR fetches the recognition model only when it has a line to read. Fails the build if broken.
COPY container/universal/build_check.py .
RUN python build_check.py && rm build_check.py

ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["app.handler"]
