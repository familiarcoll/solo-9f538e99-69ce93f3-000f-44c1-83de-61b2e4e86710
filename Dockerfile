# 分类头迁移控制台 —— Flask + NumPy
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QC_DATA_DIR=/app/data \
    QC_HOST=0.0.0.0 \
    QC_PORT=8000

WORKDIR /app

# 先装依赖，利用层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷贝应用与验收脚本
COPY app ./app
COPY run.py ./run.py
COPY scripts ./scripts

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=4s --start-period=8s --retries=5 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3); sys.exit(0 if r.status==200 else 1)"

# 单 worker + 多线程：Studio 的进程内 RLock 是并发边界；
# 检查点通过原子 JSON 写入持久化到 /app/data（Compose 命名卷）。
CMD ["gunicorn", "--workers", "1", "--threads", "8", "--bind", "0.0.0.0:8000", "--timeout", "60", "app.wsgi:app"]
