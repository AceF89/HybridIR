# HybridIR -- reproducible container for the retrieval/eval harness.
#
# The core install is deliberately light (no torch), so `hybridir eval-demo` and
# BM25 retrieval run in a small image. Build with the `models` extra when you want
# dense / SPLADE / cross-encoder stages:
#     docker build --build-arg EXTRAS=".[models]" -t hybridir .
FROM python:3.12-slim

# uv: fast, deterministic installs (pinned)
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

ARG EXTRAS="."
WORKDIR /app

# copy only what the build backend needs first, so deps cache across source edits
COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache "${EXTRAS}"

ENTRYPOINT ["hybridir"]
CMD ["--help"]
