# YOLO Vision Dashboard — common tasks.
#
#   make install    set up both backend and frontend
#   make dev        how to run both dev servers
#   make test       run the backend test suite
#
# On Windows, run these from Git Bash, or use the commands they wrap directly.

.PHONY: help install install-backend install-frontend dev dev-backend dev-frontend \
        test test-slow lint build docker-up docker-down docker-logs clean clean-db

BACKEND  := backend
FRONTEND := frontend
VENV     := $(BACKEND)/.venv
PY       := $(VENV)/bin/python
PIP      := $(VENV)/bin/pip

# Windows virtualenvs put executables in Scripts/ rather than bin/.
ifeq ($(OS),Windows_NT)
	PY  := $(VENV)/Scripts/python.exe
	PIP := $(VENV)/Scripts/pip.exe
endif

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ------------------------------------------------------------------ setup ---
install: install-backend install-frontend ## Install everything

install-backend: ## Create the venv and install Python dependencies
	python -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r $(BACKEND)/requirements.txt -r $(BACKEND)/requirements-dev.txt

install-frontend: ## Install npm dependencies
	cd $(FRONTEND) && npm install

# -------------------------------------------------------------------- dev ---
dev: ## Print the two commands needed to run the stack
	@echo "Run these in two terminals:"
	@echo "  make dev-backend"
	@echo "  make dev-frontend"
	@echo "Then open http://localhost:5173"

dev-backend: ## Start the FastAPI server with auto-reload
	cd $(BACKEND) && .venv/bin/uvicorn app.main:app --reload --port 8000

dev-frontend: ## Start the Vite dev server
	cd $(FRONTEND) && npm run dev

# ------------------------------------------------------------------- test ---
test: ## Run the backend test suite (no model download needed)
	cd $(BACKEND) && .venv/bin/pytest

test-slow: ## Run integration tests against the real YOLO weights
	cd $(BACKEND) && .venv/bin/pytest -m slow

lint: ## Lint and type-check both sides
	cd $(BACKEND) && .venv/bin/ruff check app tests
	cd $(FRONTEND) && npm run typecheck

build: ## Build the frontend for production
	cd $(FRONTEND) && npm run build

# ----------------------------------------------------------------- docker ---
docker-up: ## Build and start the full stack on http://localhost:8080
	docker compose up --build

docker-down: ## Stop the stack
	docker compose down

docker-logs: ## Follow backend logs
	docker compose logs -f backend

# ------------------------------------------------------------------ clean ---
clean: ## Remove build artefacts and caches
	rm -rf $(FRONTEND)/dist $(FRONTEND)/node_modules/.vite
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	find . -type d -name .ruff_cache -prune -exec rm -rf {} +

clean-db: ## Delete the detection database (irreversible)
	rm -f data/detections.db data/detections.db-wal data/detections.db-shm
