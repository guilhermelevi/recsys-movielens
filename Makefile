.PHONY: install run test lint evaluate docker-up docker-down docker-test demo

install:      ## cria .venv e instala dependências
	./scripts/install.sh
run:          ## API local com SQLite
	./scripts/run.sh
test:         ## testes + cobertura
	./scripts/test.sh
evaluate:     ## avaliação offline (gera reports/metrics.md)
	python -m evaluation.evaluate
docker-up:    ## API + Postgres
	./scripts/run_docker.sh
docker-down:
	docker compose down
docker-test:  ## testes dentro do container
	docker compose --profile test run --rm tests
demo:         ## demonstração com curl
	./scripts/demo.sh

lint:         ## ruff
	ruff check . && ruff format --check .
