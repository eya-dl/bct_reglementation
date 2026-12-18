# Assistant Réglementaire des Changes (BCT) — image Python commune :
#   - interface Streamlit (commande par défaut)
#   - API FastAPI pour l'interface React (commande remplacée dans docker-compose.yml)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# torch CPU (évite ~3 Go de bibliothèques CUDA), puis le reste des dépendances
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.0
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# Code de l'application
COPY streamlit.py pipeline.py config.py state.py graph.py nodes.py routers.py \
     tools.py evaluators.py retriever.py decomposer.py chunk.py memory.py telemetry.py api.py ./
# Corpus nettoyé (lu au démarrage pour reconstruire les chunks)
COPY pdf_chunks/*_clean.md ./pdf_chunks/

# Index (chroma_db/, bm25_store.pkl) et modèles (/models) sont montés en volumes :
# voir docker-compose.yml.
RUN useradd --create-home --uid 1000 app && mkdir -p /models /app/data && chown -R app:app /app /models
USER app

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "streamlit.py", "--server.address=0.0.0.0", "--server.port=8501"]
