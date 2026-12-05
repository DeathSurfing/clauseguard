CARGO ?= cargo
COMPOSE ?= docker compose

.PHONY: build check test run fmt fmt-check clippy up down smoke

build:
	$(CARGO) build --release

check:
	$(CARGO) check
	$(CARGO) test

test:
	$(CARGO) test

run:
	$(CARGO) run -p clauseguard-runner

fmt:
	$(CARGO) fmt

fmt-check:
	$(CARGO) fmt --check

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

up:
	$(COMPOSE) up --build

down:
	$(COMPOSE) down

smoke:
	curl -fsS http://127.0.0.1:$${PORT:-8080}/health
	curl -fsS http://127.0.0.1:$${PORT:-8080}/v1/rules | head -c 400
