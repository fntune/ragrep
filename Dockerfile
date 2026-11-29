FROM node:20-bookworm-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

FROM rust:1.99.0-bookworm AS build

RUN apt-get update && \
    apt-get install -y --no-install-recommends cmake pkg-config zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY README.md ./
COPY rust/Cargo.toml rust/Cargo.lock ./rust/
COPY rust/build.rs ./rust/build.rs
COPY rust/src ./rust/src
COPY rust/engine ./rust/engine
COPY rust/benches ./rust/benches
# The Rust build embeds the dashboard from the crate-local directory.
COPY --from=ui /ui/dist ./rust/webdist

RUN cargo build --manifest-path rust/Cargo.toml --release --bin ragrep

FROM debian:bookworm-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /src/rust/target/release/ragrep /usr/local/bin/ragrep
COPY config.toml ./config.toml

ENV RAGREP_CONFIG=/app/config.toml
EXPOSE 8080

CMD ["ragrep", "serve", "--host", "0.0.0.0", "--port", "8080"]
