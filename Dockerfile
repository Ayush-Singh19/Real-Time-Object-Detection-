ARG TRT_BASE_IMAGE=nvcr.io/nvidia/tensorrt:24.02-py3
FROM ${TRT_BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

ARG APP_USER=appuser
ARG APP_UID=10001
ARG APP_GID=10001

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender1 \
    libglib2.0-0 \
    libgl1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r /tmp/requirements.txt

RUN groupadd --gid ${APP_GID} ${APP_USER} && \
    useradd --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /bin/bash ${APP_USER}

COPY . /workspace
RUN chown -R ${APP_USER}:${APP_USER} /workspace

USER ${APP_USER}

EXPOSE 8000

CMD ["python3", "-m", "app.main", "--config", "configs/default.yaml"]
