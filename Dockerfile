# Bilingual Search Agent - CPU-only image
FROM python:3.11-slim

# Streamlit settings via environment so the CMD stays short, plus data locations
# that the non-root user can actually write to.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    NLTK_DATA=/usr/local/share/nltk_data \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# CPU-only PyTorch from the PyTorch CPU index. Installed on its own line so pip
# resolves it against that index and never downloads the multi-GB CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1

# Remaining dependencies (requirements.txt pins torch==2.14.1, already satisfied).
# The spaCy English model comes from requirements.txt as a wheel URL.
COPY requirements.txt ./
RUN pip install -r requirements.txt

# NLTK corpora used by preprocessing, downloaded at build time so the running
# container needs no NLTK downloads. punkt_tab is required by NLTK >= 3.9.
RUN python -c "import nltk; [nltk.download(p, download_dir='/usr/local/share/nltk_data', quiet=True) for p in ('stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4')]" \
 && python -c "import nltk; from nltk.corpus import stopwords; from nltk.tokenize import word_tokenize; print(len(stopwords.words('arabic')), word_tokenize('Cairo is the capital.'))"

# Non-root runtime user.
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /home/app/.cache/huggingface \
 && chown -R app:app /home/app

COPY --chown=app:app . .

USER app

EXPOSE 8501

# Streamlit's own health endpoint. Uses the stdlib so no curl is installed.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read().strip() == b'ok' else 1)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
