#!/bin/bash
# Ubuntu / Kaggle / Colab: system tools and the two parser environments
set -e
apt-get update -qq && apt-get install -y -qq tesseract-ocr tesseract-ocr-hin poppler-utils
pip install -q uv && pip install -q -r requirements.txt
uv venv --python 3.12 .venv-docling && uv pip install --python .venv-docling/bin/python -r requirements-docling.txt
uv venv --python 3.12 .venv-unstructured && uv pip install --python .venv-unstructured/bin/python -r requirements-unstructured.txt
