FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY grounded_rag ./grounded_rag
RUN pip install --no-cache-dir ".[api,dense]"
COPY config.yaml ./
COPY configs ./configs
COPY data ./data
EXPOSE 8080
CMD ["grounded-rag", "-c", "configs/local-llm.yaml", "serve", "--port", "8080"]
