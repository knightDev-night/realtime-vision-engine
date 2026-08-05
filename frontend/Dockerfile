# =============================================================================
# YOLO Vision Dashboard — frontend image
#
# Stage 1 compiles the React app to static files.
# Stage 2 serves them with nginx, which also proxies /api and /ws to the
# backend so the browser only ever talks to a single origin (no CORS, and
# WebSockets work through the same host and port).
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: build
# -----------------------------------------------------------------------------
FROM node:20-alpine AS builder

WORKDIR /app

# Copy manifests first. Docker caches this layer, so `npm ci` re-runs only when
# dependencies actually change — not on every source edit.
COPY package.json package-lock.json* ./
RUN npm ci

COPY . .

# Vite inlines VITE_* variables at build time, so they must be present now.
# Left empty by default: the app then uses same-origin relative URLs, which is
# exactly right when nginx proxies the API.
ARG VITE_API_BASE=""
ARG VITE_WS_BASE=""
ENV VITE_API_BASE=${VITE_API_BASE} \
    VITE_WS_BASE=${VITE_WS_BASE}

RUN npm run build

# -----------------------------------------------------------------------------
# Stage 2: serve
# -----------------------------------------------------------------------------
FROM nginx:1.27-alpine AS runtime

COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget --quiet --tries=1 --spider http://localhost/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
