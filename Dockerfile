FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py batching.py ./
COPY templates/ templates/

EXPOSE 8080
# 单 worker 多线程：拼批状态在进程内存中，不能多 worker
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--bind", "0.0.0.0:8080", "app:app"]
