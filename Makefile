.PHONY: install demo run test lint format pipeline evaluate evaluate-demo docker-demo clean

PY ?= python

install:            ## Install the package with dev tools
	$(PY) -m pip install -e ".[dev]"

demo:               ## Generate the synthetic sample dataset and build its artifacts
	$(PY) -m recsys.sample_data --out data/sample
	$(PY) -m recsys.pipeline --data-dir data/sample --artifact-dir artifacts/sample

run:                ## Launch the app (uses artifacts/ if present, else set RECSYS_ARTIFACT_DIR)
	streamlit run app.py

run-demo:           ## Launch the app on the synthetic demo artifacts
	RECSYS_ARTIFACT_DIR=artifacts/sample streamlit run app.py

pipeline:           ## Build artifacts from the full dataset in data/
	$(PY) -m recsys.pipeline --data-dir data --artifact-dir artifacts

evaluate:           ## Offline evaluation on the full-dataset artifacts -> reports/evaluation.md
	$(PY) -m recsys.evaluation --artifact-dir artifacts --out reports/evaluation.md

evaluate-demo:      ## Offline evaluation on the synthetic artifacts (plumbing sanity check only)
	$(PY) -m recsys.evaluation --artifact-dir artifacts/sample --out reports/evaluation_demo.md

test:               ## Run tests with coverage
	$(PY) -m pytest --cov=recsys --cov-report=term-missing

lint:               ## Static checks
	ruff check . && ruff format --check .

format:             ## Auto-format
	ruff check . --fix && ruff format .

docker-demo:        ## Build and run the container on the synthetic demo artifacts
	docker build --build-arg ARTIFACTS=artifacts/sample -t spotify-hybrid-recsys:demo .
	docker run --rm -p 8000:8000 spotify-hybrid-recsys:demo

clean:
	rm -rf .pytest_cache .ruff_cache .coverage reports
