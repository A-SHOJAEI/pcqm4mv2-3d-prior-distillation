PIP ?= .venv/bin/pip
SHELL := /usr/bin/env bash

PYTHON ?= .venv/bin/python
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
CONFIG ?= configs/smoke.yaml

.PHONY: setup data train eval report all clean

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	@bash scripts/setup_venv.sh "$(PYTHON)" "$(VENV)"
	@$(PIP) install --upgrade pip==24.3.1 setuptools==75.6.0 wheel==0.45.1
	@$(PIP) install -r requirements.txt

data:
	@$(PY) -m pcqm4m_prior.cli data --config $(CONFIG)

train:
	@$(PY) -m pcqm4m_prior.cli train --config $(CONFIG)

eval:
	@$(PY) -m pcqm4m_prior.cli eval --config $(CONFIG)

report:
	@$(PY) -m pcqm4m_prior.cli report --config $(CONFIG)

all: setup data train eval report

clean:
	rm -rf artifacts
