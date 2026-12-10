IMAGE ?= ghcr.io/wilbertsan/qwen-image
TAG    ?= main

.PHONY: help test build push

help:
	@echo "make test    - roda os testes offline (venv precisa existir)"
	@echo "make build   - build da imagem Docker"
	@echo "make push    - push para $(IMAGE):$(TAG)"

test:
	.venv/bin/python -m pytest -q

build:
	docker build -t $(IMAGE):$(TAG) .

push: build
	docker push $(IMAGE):$(TAG)
