# Trixie, not bookworm: the prebuilt ONNX Runtime that `ort` downloads needs
# glibc 2.38+ (`__isoc23_strtol`), which bookworm's 2.36 does not provide.
FROM rust:trixie AS builder

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# laya-onnx enables ort's download-binaries feature by default, so the CPU
# ONNX Runtime is fetched during this build. No Python runs in the image.
# Two jobs keeps the release build inside a small Dokploy host's memory.
ENV CARGO_BUILD_JOBS=2
RUN cargo build --release --locked -p clauseguard-runner

RUN mkdir -p /out/lib \
    && cp target/release/clauseguard-runner /out/ \
    && find target/release -name 'libonnxruntime.so*' -exec cp {} /out/lib/ \;

FROM debian:trixie-slim

# libgomp1 is required by ONNX Runtime; libstdc++6 by the Pdfium shared object.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# Linux Pdfium, pinned so a rebuild does not silently change the PDF renderer.
ARG PDFIUM_RELEASE=chromium%2F8193
RUN mkdir -p /usr/local/lib/pdfium \
    && curl -fsSL \
        "https://github.com/bblanchon/pdfium-binaries/releases/download/${PDFIUM_RELEASE}/pdfium-linux-x64.tgz" \
        | tar -xz -C /usr/local/lib/pdfium \
    && test -s /usr/local/lib/pdfium/lib/libpdfium.so


WORKDIR /app

COPY --from=builder /out/clauseguard-runner /usr/local/bin/clauseguard-runner
COPY --from=builder /out/lib /usr/local/lib/clauseguard
COPY playbooks /app/playbooks

ENV BIND_ADDR=0.0.0.0:8080 \
    MODEL_DIR=/models/clauseguard-laya-indic \
    MODEL_LABEL="Laya base (not legal-tuned)" \
    MODEL_CHECKPOINT=multilingual \
    PLAYBOOK_PATH=/app/playbooks/indic_legal.yaml \
    MODEL_REQUIRED=true \
    DEVICE=cpu \
    RUST_LOG=info \
    PDFIUM_LIBRARY_PATH=/usr/local/lib/pdfium/lib/libpdfium.so \
    LD_LIBRARY_PATH=/usr/local/lib/clauseguard:/usr/local/lib/pdfium/lib

RUN ldconfig

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["clauseguard-runner"]
