FROM rust:bookworm AS builder

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# laya-onnx enables ort's download-binaries feature by default, so the CPU
# ONNX Runtime is fetched during this build. No Python runs in the image.
RUN cargo build --release --locked -p clauseguard-runner

RUN mkdir -p /out/lib \
    && cp target/release/clauseguard-runner /out/ \
    && find target/release -name 'libonnxruntime.so*' -exec cp {} /out/lib/ \;

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /out/clauseguard-runner /usr/local/bin/clauseguard-runner
COPY --from=builder /out/lib /usr/local/lib/clauseguard
COPY playbooks /app/playbooks

ENV BIND_ADDR=0.0.0.0:8080 \
    MODEL_DIR=/models/clauseguard-laya-indic \
    PLAYBOOK_PATH=/app/playbooks/indic_legal.yaml \
    MODEL_REQUIRED=true \
    DEVICE=cpu \
    RUST_LOG=info \
    LD_LIBRARY_PATH=/usr/local/lib/clauseguard

RUN ldconfig

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["clauseguard-runner"]
