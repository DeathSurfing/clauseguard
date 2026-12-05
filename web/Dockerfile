# syntax=docker/dockerfile:1

FROM node:22-alpine AS deps
WORKDIR /app
ENV PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1
COPY package.json package-lock.json ./
RUN npm ci

FROM node:22-alpine AS builder
WORKDIR /app
ENV PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1

# Download the browser model before copying the source, so a code change does
# not invalidate the 646 MB model layer on every deploy.
RUN apk add --no-cache ca-certificates curl \
    && mkdir -p public/models/fp16 \
    && curl -fsSL \
        "https://huggingface.co/DeathSurfing/clauseguard-laya-base-onnx/resolve/main/fp16/model.onnx" \
        -o public/models/fp16/model.onnx \
    && test -s public/models/fp16/model.onnx

COPY --from=deps /app/node_modules ./node_modules
COPY . .

# NEXT_PUBLIC_* values and the rewrite origin are compiled into the build.
ARG NEXT_PUBLIC_USE_MOCK=false
ARG NEXT_PUBLIC_LOCAL_INFERENCE=true
ARG API_ORIGIN=http://runner:8080
ENV NEXT_PUBLIC_USE_MOCK=$NEXT_PUBLIC_USE_MOCK \
    NEXT_PUBLIC_LOCAL_INFERENCE=$NEXT_PUBLIC_LOCAL_INFERENCE \
    API_ORIGIN=$API_ORIGIN \
    NEXT_TELEMETRY_DISABLED=1

RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN addgroup -S nodejs && adduser -S nextjs -G nodejs

COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
COPY --from=builder --chown=nextjs:nodejs /app/public ./public

USER nextjs
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD wget -qO- http://127.0.0.1:3000/ >/dev/null || exit 1

CMD ["node", "server.js"]
