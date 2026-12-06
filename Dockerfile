FROM python:3.11-slim

WORKDIR /app

# 安装 uv 加速依赖解析与虚拟环境构建
RUN pip install --no-cache-dir uv

COPY pyproject.toml ./
COPY src ./src
COPY skills ./skills
COPY evals ./evals

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]