# 🎬 Recomendador de Filmes: FastAPI + Docker
[![CI](https://github.com/guilhermelevi/recsys-movielens/actions/workflows/ci.yml/badge.svg)](https://github.com/guilhermelevi/recsys-movielens/actions/workflows/ci.yml)

Sistema de recomendação **híbrido** (colaborativo + conteúdo + popularidade)
sobre o MovieLens, servido por uma API FastAPI com Postgres, containerizado
com Docker, com testes e avaliação offline.

**Destaques**

- **Híbrido adaptativo.** O peso do filtro colaborativo cresce com o histórico
  do usuário, e o conteúdo e a popularidade seguram o *cold start*.
- **Atualizações em tempo real.** Uma nota nova muda a próxima recomendação sem
  retreinar o modelo (*fold-in* da SVD).
- **Explicável.** Cada recomendação traz o porquê: *"Quem gostou de 'Matrix'
  também gostou deste."*
- **Avaliado com rigor.** Split treino/validação/teste e métricas
  Precision/Recall/NDCG@10 contra um baseline: **+56% de NDCG sobre popularidade**.
- **61 testes** (unitários e de integração), com **98% de cobertura**, rodando
  no CI a cada Pull Request, inclusive dentro do Docker.

Os detalhes do modelo e as decisões de design estão em **[docs/MODELO.md](docs/MODELO.md)**.

---

## Como executar

### Opção 1: Docker (recomendado)

Pré-requisito: Docker com Compose v2.

```bash
docker compose up -d --build      # ou: ./scripts/run_docker.sh
```

Isso sobe dois serviços:

| Serviço | O que é | Porta |
|---|---|---|
| `db` | PostgreSQL 17 com volume persistente | interna |
| `api` | FastAPI + modelo | `8000` |

Na primeira subida, a API baixa o MovieLens (~1 MB), carrega no Postgres e treina
o modelo (alguns segundos). Depois disso, abra **http://localhost:8000/docs**.

```bash
docker compose logs -f api                     # acompanhar a carga
docker compose --profile test run --rm tests   # rodar os testes dentro do container
docker compose down                            # parar (add -v para apagar o banco)
```

### Opção 2: Local, sem Docker (usa SQLite)

Pré-requisito: Python 3.11 ou mais recente.

```bash
./scripts/install.sh              # cria .venv e instala dependências
source .venv/bin/activate
./scripts/run.sh                  # API em http://localhost:8000/docs
```

### Testes e avaliação

```bash
./scripts/test.sh                     # pytest + cobertura
python -m evaluation.evaluate         # avaliação offline completa (~6 min)
python -m evaluation.evaluate --quick # versão rápida (~1 min)
```

Com `make` instalado: `make install`, `make run`, `make test`, `make evaluate`,
`make docker-up`, `make docker-test` e `make demo`.

---

## Problemas comuns

- **Porta 8000 ocupada:** se outro serviço estiver usando a porta `8000`, encerre
  o processo ou altere o mapeamento de portas no `docker-compose.yml` (por
  exemplo, `"8001:8000"`).
- **Docker parado:** erros como `cannot connect to the Docker daemon` indicam
  que o serviço do Docker não está ativo. Abra o Docker Desktop (Windows/Mac) ou
  inicie o daemon (`sudo systemctl start docker` no Linux) e tente novamente.
- **Primeira carga demorada:** na primeira execução, o Docker faz o build da
  imagem, baixa o MovieLens, popula o Postgres e treina o modelo. Isso pode
  levar alguns minutos dependendo da conexão; acompanhe o progresso com
  `docker compose logs -f api` e valide em `http://localhost:8000/health`.
- **Apagar o banco e começar do zero:** o volume do Postgres persiste os dados
  entre execuções. Para removê-lo junto com os containers, rode:
  ```bash
  docker compose down -v
  ```

---

## Endpoints

A documentação interativa (Swagger UI) fica em `/docs` e a alternativa (ReDoc) em `/redoc`.

| Método | Rota | Requisito do trabalho | Descrição |
|---|---|---|---|
| `POST` | `/users` | Adicionar usuários | Cria usuário, com gêneros favoritos e notas iniciais opcionais |
| `GET` | `/users/{id}` | | Dados do usuário |
| `GET` | `/users/{id}/ratings` | | Notas do usuário |
| `PUT` | `/users/{id}/ratings/{item_id}` | Atualizar preferências | Cria ou altera uma nota |
| `DELETE` | `/users/{id}/ratings/{item_id}` | Atualizar preferências | Remove uma nota |
| `PUT` | `/users/{id}/preferences` | Atualizar preferências | Atualiza gêneros e várias notas de uma vez |
| `GET` | `/users/{id}/recommendations` | Obter recomendações | Top-k com explicação (`k`, `strategy`) |
| `POST` | `/items` | Adicionar itens | Cadastra filme (gêneros e tags) |
| `GET` | `/items` | | Busca por título ou gênero, com paginação |
| `GET` | `/items/{id}` | | Detalhe, nº de notas e média |
| `GET` | `/items/{id}/similar` | | Filmes parecidos, com o motivo (`k`, `strategy`: `hybrid`, `collaborative` ou `content`) |
| `GET` | `/genres` | | Gêneros válidos |
| `POST` | `/admin/retrain` | | Retreina o modelo com o estado atual do banco |
| `GET` | `/health` | | Status e estatísticas do modelo |

`strategy` aceita `hybrid` (padrão), `collaborative`, `content` ou `popular`.
Útil para comparar as abordagens ao vivo.

### Exemplo

```bash
# 1. Usuário novo com gêneros favoritos (cold start)
curl -X POST localhost:8000/users -H 'Content-Type: application/json' \
     -d '{"name": "Caio", "favorite_genres": ["Sci-Fi", "Thriller"]}'
# → {"id": 611, ...}

# 2. Avalia Matrix, Inception e Interstellar
curl -X PUT localhost:8000/users/611/preferences -H 'Content-Type: application/json' \
     -d '{"ratings": [{"item_id": 2571, "rating": 5}, {"item_id": 79132, "rating": 5},
                      {"item_id": 109487, "rating": 4.5}]}'

# 3. Recomendações
curl 'localhost:8000/users/611/recommendations?k=3'
```

```json
{
  "user_id": 611,
  "strategy_requested": "hybrid",
  "strategy_used": "hybrid",
  "weights": {"collaborative": 0.375, "content": 0.375, "popularity": 0.25},
  "items": [
    {
      "item_id": 2959,
      "title": "Fight Club (1999)",
      "genres": ["Action", "Crime", "Drama", "Thriller"],
      "score": 0.6839,
      "reason": "Quem gostou de 'Matrix, The (1999)' também gostou deste.",
      "components": {"collaborative": 0.959, "content": 0.2716, "popularity": 0.8896}
    },
    {
      "item_id": 44191,
      "title": "V for Vendetta (2006)",
      "reason": "Parecido com 'Interstellar (2014)', que você avaliou bem (em comum: Sci-Fi, IMAX).",
      "...": "..."
    }
  ]
}
```

`./scripts/demo.sh` roda esse fluxo completo, inclusive o cadastro de um filme
novo e o retreino.

---

## Resultados da avaliação offline

Teste com 20% das notas de cada usuário. Relevante = nota ≥ 4. Top-10.

| Estratégia | Histórico completo: NDCG@10 | Cold start (3 notas): NDCG@10 | Cold start: cobertura |
|---|---|---|---|
| Popularidade (baseline) | 0,167 | **0,095** | 0,1% |
| Conteúdo | 0,049 | 0,030 | 8,1% |
| Colaborativo | 0,259 | 0,072 | 6,5% |
| **Híbrido** | **0,262** | 0,087 | 2,4% |

O híbrido é o melhor com histórico. No cold start chega perto da popularidade
e, diferente dela, personaliza. A análise completa está em
[docs/MODELO.md](docs/MODELO.md#6-avaliação-offline) e a busca de
hiperparâmetros em [reports/metrics.md](reports/metrics.md).

Também testamos centralizar as notas pela média de cada usuário antes da SVD
(`SVD_CENTER=true`). Isso reduz as recomendações ruins (filmes que o usuário
avaliou com nota ≤ 2) de 1,20% para 0,53% do top-10, mas derruba o NDCG@10
completo de 0,262 para 0,169. Por isso a opção existe, mas fica desligada por
padrão.

---

## Estrutura do projeto

```
.
├── app/                    # API FastAPI
│   ├── recommender/        # modelo (ML puro, testável isoladamente)
│   ├── routers/            # endpoints
│   ├── main.py  service.py  models.py  schemas.py  seed.py  dataset.py ...
├── evaluation/evaluate.py  # avaliação offline
├── reports/                # métricas geradas
├── tests/                  # unitários (recomendador) + integração (API + banco)
├── docs/MODELO.md          # modelo e decisões de design
├── .github/workflows/      # CI: lint, testes e Docker
├── scripts/                # install, run, run_docker, test, demo
├── data/                   # MovieLens (baixado automaticamente, fora do Git)
├── Dockerfile              # multi-stage: runtime e test
├── docker-compose.yml      # api + postgres (+ tests no profile "test")
└── requirements*.txt
```

## Configuração

Variáveis de ambiente (todas opcionais):

| Variável | Padrão | Descrição |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./recsys.db` | Qualquer URL SQLAlchemy (o compose usa Postgres) |
| `DATA_DIR` | `./data` | Onde ficam os CSVs do MovieLens |
| `DATA_URL` | GroupLens | URL do zip `ml-latest-small` |
| `SEED_ON_STARTUP` | `true` | Carrega o MovieLens se o banco estiver vazio |
| `N_FACTORS` | `50` | Fatores latentes da SVD |
| `SHRINKAGE` | `5` | Nº de notas em que o colaborativo chega a 50% do peso |
| `CONTENT_SHARE` | `0.2` | Fatia do conteúdo no peso que sobra do colaborativo |
| `SVD_CENTER` | `false` | Centraliza as notas pela média de cada usuário na SVD (nota abaixo da média puxa contra) |

## Equipe

| Integrante | GitHub | Contribuições |
|---|---|---|
| Guilherme Levi | [guilhermelevi](https://github.com/guilhermelevi) | Base do sistema (API, modelo híbrido, Docker, testes, avaliação e documentação); validação de gêneros no cadastro de filmes ([#3](https://github.com/guilhermelevi/recsys-movielens/pull/3)); endpoint de filmes similares ([#4](https://github.com/guilhermelevi/recsys-movielens/pull/4)); README final e release v1.0 ([#7](https://github.com/guilhermelevi/recsys-movielens/pull/7)) |
| Caio Bandeira | [CaioBandeira7](https://github.com/CaioBandeira7) | SVD com notas centralizadas e variável `SVD_CENTER` ([#2](https://github.com/guilhermelevi/recsys-movielens/pull/2)); avaliação dessa opção, métrica de recomendações ruins e registro da decisão em `docs/MODELO.md` ([#5](https://github.com/guilhermelevi/recsys-movielens/pull/5)) |
| Marcelo | [Marcello-ARS](https://github.com/Marcello-ARS) | Integração contínua no GitHub Actions: lint, formatação e testes com cobertura ([#1](https://github.com/guilhermelevi/recsys-movielens/pull/1)); testes dentro do Docker, verificação do `/health` com API + Postgres e guia de problemas comuns ([#6](https://github.com/guilhermelevi/recsys-movielens/pull/6)) |

**Como trabalhamos.** A base foi publicada por Guilherme em 23/11/2026. A partir
daí, cada melhoria entrou por um Pull Request próprio, sem push direto na
`main`, e só foi integrada com o CI verde. Os primeiros PRs tiveram revisão
cruzada ([#1](https://github.com/guilhermelevi/recsys-movielens/pull/1) revisado
por Guilherme, [#2](https://github.com/guilhermelevi/recsys-movielens/pull/2) por
Marcelo e [#3](https://github.com/guilhermelevi/recsys-movielens/pull/3) por
Caio). Depois, para cumprir o prazo, cada autor passou a integrar o próprio PR
assim que o CI passava. O histórico completo está na
[lista de Pull Requests](https://github.com/guilhermelevi/recsys-movielens/pulls?q=is%3Apr).

## Dados e créditos

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19.
https://doi.org/10.1145/2827872. Os dados não são redistribuídos neste
repositório, conforme a licença da GroupLens.