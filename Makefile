.PHONY: install install-dev install-all test test-cov lint format clean docs

PYTHON := python3
PIP := pip3

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev]"

install-vision:
	$(PIP) install -e ".[vision]"

install-all:
	$(PIP) install -e ".[all,dev]"

test:
	$(PYTHON) -m pytest tests/ -v

test-cov:
	$(PYTHON) -m pytest tests/ --cov=semanticnav --cov-report=html --cov-report=term-missing -v

test-fast:
	$(PYTHON) -m pytest tests/ -v -x --tb=short

lint:
	flake8 semanticnav/ tests/ scripts/ --max-line-length=120 --ignore=E203,W503
	mypy semanticnav/ --ignore-missing-imports

format:
	black semanticnav/ tests/ scripts/ --line-length=120
	isort semanticnav/ tests/ scripts/

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/ .coverage htmlcov/ .pytest_cache/

run-demo:
	$(PYTHON) scripts/run_navigation.py \
		--instruction "Walk through the hallway and turn left at the kitchen" \
		--mode simulation \
		--visualize

eval-r2r:
	$(PYTHON) scripts/eval_r2r.py \
		--data-path data/R2R \
		--split val_unseen \
		--output-dir outputs/eval_results \
		--max-episodes 100

build-map:
	$(PYTHON) scripts/build_map.py \
		--trajectory-data data/trajectories/sample.json \
		--output-path outputs/maps/sample_map.json

visualize:
	$(PYTHON) scripts/visualize_trajectory.py \
		--map-path outputs/maps/sample_map.json \
		--trajectory-path outputs/eval_results/trajectory.json \
		--save-path outputs/figures/trajectory.png

check-imports:
	$(PYTHON) -c "import semanticnav; print('Import OK:', semanticnav.__version__)"

.DEFAULT_GOAL := help

help:
	@echo "SemanticNav - LLM-guided Indoor Navigation"
	@echo ""
	@echo "Targets:"
	@echo "  install        Install package in editable mode"
	@echo "  install-dev    Install with dev dependencies"
	@echo "  install-all    Install all optional dependencies"
	@echo "  test           Run tests"
	@echo "  test-cov       Run tests with coverage report"
	@echo "  lint           Run flake8 + mypy"
	@echo "  format         Run black + isort"
	@echo "  clean          Remove build artifacts"
	@echo "  run-demo       Run navigation demo"
	@echo "  eval-r2r       Run R2R evaluation"
	@echo "  build-map      Build topological map from trajectory"
	@echo "  visualize      Visualize navigation trajectory"
