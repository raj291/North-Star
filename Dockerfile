FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[backend]"

RUN mkdir -p /app/outputs/events
VOLUME ["/app/outputs/events"]
EXPOSE 8000

CMD ["construction-safety", "backend", "serve", "--database", "/app/outputs/events/events.db", "--host", "0.0.0.0", "--port", "8000"]
