FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

FROM rust:1.100.1-bookworm AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake pkg-config zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY .cargo/config.toml .cargo/config.toml
COPY README.md ./
COPY rust/ ./rust/
COPY --from=ui /ui/dist ./ui/dist
RUN cargo build --locked --manifest-path rust/Cargo.toml --release --bin ragrep

FROM node:22-bookworm-slim
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl git && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 ragrep && \
    useradd --uid 10001 --gid ragrep --create-home ragrep && \
    install -d -o ragrep -g ragrep /app/data

WORKDIR /app
COPY --from=build /src/rust/target/release/ragrep /usr/local/bin/ragrep
COPY plugins/ /usr/local/share/ragrep/plugins/
COPY LICENSE /usr/local/share/ragrep/LICENSE
COPY config.toml ./config.toml
COPY --chown=ragrep:ragrep examples/quickstart/handbook.jsonl ./data/raw/handbook/records.jsonl
ENV RAGREP_CONFIG=/app/config.toml
USER 10001:10001
RUN ragrep ingest --index handbook
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD curl --fail --silent --show-error http://127.0.0.1:8080/live >/dev/null || exit 1
CMD ["ragrep", "serve", "--host", "0.0.0.0", "--port", "8080"]
