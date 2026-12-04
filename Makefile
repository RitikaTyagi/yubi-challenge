.PHONY: run test local

run:
	docker build -t yubi-mm .
	docker run --rm yubi-mm

test:
	docker build -t yubi-mm .
	docker run --rm yubi-mm python -m pytest -q

local:
	PYTHONPATH=src python -m mm.run
