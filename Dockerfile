FROM python:3.12-slim
WORKDIR /srv
RUN useradd --create-home app && mkdir data && chown app data
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
USER app
# Downloads the embedding model while building, so the container starts quickly.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/home/app/models')"
ENV FASTEMBED_CACHE_PATH=/home/app/models
COPY app app
VOLUME /srv/data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0"]
