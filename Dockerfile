# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv
FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --extra runtime --no-dev --no-install-project --no-cache
COPY src ./src
RUN uv sync --locked --extra runtime --no-dev --no-editable --no-cache

FROM python:3.13-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3
RUN groupadd -g 10001 atlas && useradd --no-log-init -u 10001 -g atlas -s /usr/sbin/nologin atlas \
    && install -d -o atlas -g atlas -m 0700 /var/lib/neuralatlas \
    && install -d -m 0555 /models
COPY --from=build /build/.venv /build/.venv
ENV PATH="/build/.venv/bin:$PATH" NEURALATLAS_STATE=/var/lib/neuralatlas NEURALATLAS_MODELS=/models \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER atlas
ENTRYPOINT ["neuralatlas"]
CMD ["serve"]
