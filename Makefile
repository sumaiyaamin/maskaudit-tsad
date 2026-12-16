.PHONY: test smoke data
test:
	python -m pytest -q
smoke:
	python scripts/smoke_synthetic.py
data:
	python scripts/download_data.py --dataset smd --dataset psm
