FROM apache/airflow:3.4.1-python3.12

# ChemBot's packages get their own environment, separate from Airflow's.
USER root
RUN mkdir -p /opt/chembot /opt/chembot-venv /opt/chembot-models \
    && chown airflow:0 /opt/chembot /opt/chembot-venv /opt/chembot-models
USER airflow

COPY requirements.txt /tmp/chembot-requirements.txt
RUN python -m venv /opt/chembot-venv \
    && /opt/chembot-venv/bin/pip install --no-cache-dir -r /tmp/chembot-requirements.txt

# Download the embedding model once, at build time.
ENV FASTEMBED_CACHE_PATH=/opt/chembot-models
RUN /opt/chembot-venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2')"
