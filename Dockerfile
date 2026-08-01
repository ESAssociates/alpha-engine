FROM python:3.12-slim

WORKDIR /app

# System deps kept minimal; psycopg2-binary avoids build toolchain
COPY pyproject.toml ./
COPY alpha_engine ./alpha_engine
RUN pip install --no-cache-dir .

COPY config ./config

ENTRYPOINT []
CMD ["alpha", "--help"]
