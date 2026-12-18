CONFIG ?= baseline
CONCURRENCY ?= 4
PERSON ?= alice
SESSION ?= demo
export CONFIG

run = docker compose exec -T app python -m
.PHONY: init up health seed test eval dev load down clean chat reindex release switch summary

init:
	python3 tools/init_env.py
	sh tools/weights.sh

up: init
	docker compose build app
	docker compose up -d --wait

health:
	curl -fsS http://127.0.0.1:8083/health
	@echo

seed:
	$(run) tools.client seed

reindex:
	$(run) tools.client reindex

chat:
	docker compose exec app python -m tools.client chat $(PERSON) $(SESSION)

test: up
	$(run) tools.validate_data
	$(run) pytest -q

release: test
	python3 tools/score.py --check

summary:
	python3 tools/score.py

eval dev:
	$(run) tools.bench $@ $(CONFIG) $(CONCURRENCY)

load:
	$(run) tools.bench load $(CONFIG) $(CONCURRENCY)

switch:
	docker compose up -d --wait app

down:
	docker compose down

clean:
	docker compose down -v
