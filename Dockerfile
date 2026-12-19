FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=7860
ENV MAINT_RAG_MODE=hybrid_local
EXPOSE 7860

# 单 worker 多线程 + 会话级锁：进程内共享知识层并支持多用户并发流式响应
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "8", "--timeout", "120", "webapp:app"]
