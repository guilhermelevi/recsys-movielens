# Modelo de recomendação e decisões de design

## 1. Dados

**MovieLens ml-latest-small** (GroupLens): 100.836 avaliações (notas de 0,5 a 5),
610 usuários, 9.742 filmes com gêneros e 3.683 tags livres atribuídas por usuários.

Escolhido por ser público, limpo e pequeno o bastante para treinar em menos de
1 segundo, o que permite retreinar pela própria API. Tem também as duas fontes de
sinal de que um híbrido precisa: interações (notas) e conteúdo (gêneros e tags).

A licença do MovieLens não permite redistribuir os dados, por isso os CSVs não
vão para o Git. A aplicação baixa os arquivos na primeira execução (`app/dataset.py`).

## 2. Visão geral

```
                    ┌──────────────────────────┐
  avaliações ──────►│ Colaborativo (PureSVD)   │──┐
                    └──────────────────────────┘  │  min-max   soma
  gêneros + tags ──►│ Conteúdo (TF-IDF)        │──┼──────────► ponderada ──► top-K + explicação
                    └──────────────────────────┘  │
  avaliações ──────►│ Popularidade (bayesiana) │──┘
                    └──────────────────────────┘
```

Cada componente gera um score para os filmes que o usuário ainda não avaliou.
Os scores são normalizados para [0, 1] e somados com pesos que dependem do
tamanho do histórico do usuário.

## 3. Componentes

### 3.1 Colaborativo: PureSVD com fold-in

A matriz usuário x filme (zeros onde não há nota) é fatorada com `TruncatedSVD`
(scikit-learn): `R ≈ U Σ Vᵀ`. O score de um usuário com vetor de notas `r` é

```
score = r · V · Vᵀ
```

**Por que PureSVD e não um modelo que prevê a nota (SVD do Surprise, ALS etc.)?**

- O objetivo é ordenar um top-N, não acertar a nota. Na literatura (Cremonesi,
  Koren e Turrin, 2010), o PureSVD é um baseline forte justamente para top-N.
- **Fold-in de graça:** como o score depende só de `r` e de `V`, o vetor do
  usuário é recalculado a cada requisição a partir das notas atuais no banco.
  Usuários novos e notas novas valem **na hora, sem retreino**. Isso atende
  diretamente o requisito "atualizar as preferências de um usuário".
- Só depende de scikit-learn, sem bibliotecas difíceis de compilar no Docker.

**Limitação:** filmes cadastrados depois do último treino não têm coluna em `V`.
O conteúdo cobre esses filmes até o próximo `POST /admin/retrain`.

**Variante: notas centralizadas (`SVD_CENTER=true`).** No PureSVD, toda nota
é sinal positivo: um 1,5 pesa menos que um 5, mas ainda puxa para cima os
filmes parecidos. Por isso, quem só avaliou mal filmes de romance recebia
romance no topo. Com a centralização, cada nota vira um desvio em relação à
média do próprio usuário, no treino e no fold-in:

```
r_centralizado = nota − média_do_usuário
média_do_usuário = (soma_das_notas + 5 · média_global) / (nº_de_notas + 5)
```

Uma nota abaixo da média passa a puxar contra. A média é encolhida para a média
global para que usuários com uma única nota, ou com todas as notas iguais,
não fiquem sem sinal.

**Decisão: a variante existe, mas fica desligada por padrão.** Na avaliação
(seção 6.1), ela reduz pela metade as recomendações ruins, mas derruba em 36% o
NDCG@10 de quem tem histórico. A explicação provável é que, no MovieLens, *ter
visto* um filme já é um sinal forte de interesse. O PureSVD aproveita esse sinal
implícito, porque cada nota, mesmo baixa, marca um filme que o usuário escolheu
ver. A centralização troca esse sinal pela opinião explícita, e para o top-N isso
custa caro. A opção continua disponível por variável de ambiente para cenários
em que evitar recomendações ruins importa mais que a precisão do top-10.

### 3.2 Conteúdo: TF-IDF de gêneros e tags

Cada filme vira um documento com tokens de gênero (`g_sci_fi`, repetidos para
pesarem mais) e as tags dos usuários. O perfil do usuário é

```
perfil = Σ (nota − 2,75) · vetor_do_filme  +  3 · vetor(gêneros favoritos)
```

Nota alta puxa o perfil a favor, nota baixa puxa contra. O score de cada filme
é o cosseno com o perfil.

**Ajuste de confiança.** O conteúdo puro tem um problema conhecido: recomenda
filmes obscuros que "batem" perfeitamente no gênero mas que quase ninguém viu.
Na primeira avaliação, a estratégia só-conteúdo teve NDCG@10 = 0,005. Multiplicar
o score de conteúdo pela confiança do filme (`log(1 + nº de avaliações)`,
normalizado) levou o NDCG para 0,049, quase 10 vezes melhor, sem perder a
personalização. Filmes sem nenhuma avaliação recebem confiança 0,3 para não
serem descartados.

### 3.3 Popularidade: média bayesiana

```
média_bayesiana = (soma_das_notas + 20 · média_global) / (nº_de_notas + 20)
score           = média_bayesiana · log(1 + nº_de_notas)
```

A média bayesiana impede que um filme com uma única nota 5 apareça no topo.
É a base para usuários sem nenhum dado e o baseline da avaliação.

## 4. Combinação (híbrido ponderado)

Para um usuário com `n` avaliações:

| Componente | Peso |
|---|---|
| Colaborativo | `w_cf = n / (n + shrinkage)` |
| Conteúdo | `(1 − w_cf) · content_share` |
| Popularidade | `(1 − w_cf) · (1 − content_share)` |

- Usuário sem histórico → domina popularidade + conteúdo.
- Com 5 notas (`shrinkage = 5`) → 50% colaborativo.
- Com 100 notas → 95% colaborativo.
- Se o usuário declarou **gêneros favoritos**, `content_share` sobe para pelo
  menos 0,6: preferência explícita merece mais peso que um prior estatístico.
- Sem avaliações e sem gêneros → 100% popularidade.

Os hiperparâmetros (`n_factors = 50`, `shrinkage = 5`, `content_share = 0,2`,
`svd_center = false`) saíram da busca em grade da seção 6 e podem ser trocados
por variável de ambiente.

**Fallback explícito.** Se o cliente pede `strategy=collaborative` para um
usuário sem notas, a API não falha nem devolve lista vazia: cai para
popularidade e informa isso em `strategy_used`.

## 5. Explicabilidade

Cada recomendação traz um campo `reason` gerado a partir do componente que mais
contribuiu para o score:

| Componente dominante | Como explica | Exemplo |
|---|---|---|
| Colaborativo | filme bem avaliado pelo usuário mais próximo no espaço latente da SVD | *"Quem gostou de 'Matrix' também gostou deste."* |
| Conteúdo | filme bem avaliado mais parecido por TF-IDF + gêneros em comum | *"Parecido com 'Interstellar', que você avaliou bem (em comum: Sci-Fi, IMAX)."* |
| Conteúdo (só gêneros) | gêneros favoritos presentes no filme | *"Combina com seus gêneros favoritos: Sci-Fi, Thriller."* |
| Popularidade | média e volume de notas | *"Popular na base: nota média 4,4 em 317 avaliações."* |

O campo `components` mostra o score normalizado de cada parte, o que ajuda a
depurar e a mostrar o funcionamento na apresentação.

## 6. Avaliação offline

Script: `python -m evaluation.evaluate`. Resultados completos em `reports/metrics.md`.

**Protocolo**

1. Para cada usuário, 20% das notas vão para **teste**, sorteadas com semente fixa.
2. Do treino, mais 20% vão para **validação**. Os hiperparâmetros (`n_factors`,
   `shrinkage`, `content_share` e `svd_center`, 72 combinações) são escolhidos
   só olhando a validação, para que o teste não "vaze" para a escolha do modelo.
3. O critério da busca é a média do NDCG@10 em dois cenários: o usuário com o
   histórico completo e o usuário com só 3 notas (simulação de *cold start*).
   A API precisa servir bem os dois.
4. Um filme do teste é relevante se o usuário deu nota ≥ 4. Métricas em top-10:
   Precision, Recall, NDCG, cobertura do catálogo e **recomendações ruins**
   (fração do top-10 que o usuário avaliou com nota ≤ 2 no teste, ou seja,
   filmes que ele viu e não gostou).

**Resultados no teste**

| Cenário | Estratégia | NDCG@10 | Recall@10 | Cobertura |
|---|---|---|---|---|
| Histórico completo | popular | 0,167 | 0,100 | 0,6% |
| | colaborativo | 0,259 | 0,201 | 5,9% |
| | **híbrido** | **0,262 (+56%)** | 0,200 | 5,7% |
| Cold start (3 notas) | popular | **0,095** | 0,074 | 0,1% |
| | colaborativo | 0,072 | 0,067 | 6,5% |
| | **híbrido** | 0,087 | **0,078** | 2,4% |

**Leitura honesta dos números**

- Com histórico, o híbrido supera a popularidade em 56% de NDCG e fica um pouco
  acima do colaborativo puro.
- No cold start, a popularidade continua difícil de bater em NDCG. Isso é um
  resultado conhecido no MovieLens: filmes populares concentram as notas altas.
  Mesmo assim o híbrido ganha em Recall@10 e recomenda 24 vezes mais filmes
  distintos (2,4% vs 0,1% do catálogo). A popularidade entrega a mesma lista
  para todo mundo; o híbrido personaliza perdendo pouca precisão.
- Mais fatores na SVD não é melhor: 100 fatores tiveram desempenho pior que 50
  (overfitting em uma base com 610 usuários).

### 6.1 SVD centralizado vs PureSVD

A melhor configuração da validação para cada valor de `svd_center`, medida no
teste. O PureSVD usa `shrinkage = 5` e `content_share = 0,2`; o centralizado
usa `shrinkage = 20` e `content_share = 0`. Os dois usam `n_factors = 50`.

| svd_center | Estratégia | NDCG@10 completo | Recall@10 completo | Recs ruins@10 | NDCG@10 cold start |
|---|---|---|---|---|---|
| false (PureSVD) | colaborativo | 0,259 | 0,201 | 1,21% | 0,072 |
| false (PureSVD) | **híbrido** | **0,262** | **0,200** | 1,20% | 0,087 |
| true | colaborativo | 0,162 | 0,112 | 0,55% | 0,056 |
| true | híbrido | 0,169 | 0,120 | **0,53%** | **0,090** |

**O que os números mostram**

- **O problema que motivou a mudança é real e foi resolvido.** A fração de
  recomendações ruins cai de 1,2% para 0,5%, menos da metade.
- **O custo é alto no cenário principal.** O NDCG@10 de quem tem histórico cai de
  0,262 para 0,169 (−36%), e o Recall@10 cai ainda mais (−40%).
- **No cold start há empate.** O 0,090 contra 0,087 está dentro da variação de
  um único sorteio de teste, então não sustenta conclusão.
- Na validação, a melhor configuração centralizada teve objetivo 0,098, contra
  0,131 da melhor sem centralização. Das 36 combinações com `svd_center=false`,
  34 superaram a melhor com `svd_center=true`; as duas exceções usam 100 fatores
  e `content_share = 0,5` (tabela completa em `reports/metrics.md`).

**Decisão:** manter `SVD_CENTER=false` como padrão. Uma recomendação ruim
acontece em pouco mais de 1 de cada 100 posições do top-10 no PureSVD, enquanto
a centralização perderia mais de um terço dos acertos. A variante fica disponível e
documentada, com testes, para quem preferir o outro lado da troca.

## 7. Arquitetura da aplicação

```
app/
├── main.py            # cria a app, lifespan: cria tabelas → carga → treino
├── config.py          # variáveis de ambiente
├── database.py        # engine e sessões SQLAlchemy
├── models.py          # tabelas: users, items, ratings, user_genres
├── schemas.py         # contratos Pydantic (viram o Swagger)
├── service.py         # modelo em memória + ponte com o banco
├── seed.py            # carga inicial do MovieLens
├── dataset.py         # download do MovieLens
├── routers/           # users, items, admin
└── recommender/       # ML puro, sem dependência de banco ou FastAPI
    ├── collaborative.py
    ├── content.py
    ├── popularity.py
    ├── hybrid.py
    └── data.py
```

**Decisões**

- **ML separado da API.** `app/recommender` não importa FastAPI nem SQLAlchemy:
  recebe DataFrames e dicionários. Assim é testado isoladamente e reaproveitado
  pela avaliação offline sem subir servidor.
- **Banco como fonte da verdade, modelo em memória.** Usuários, itens e notas
  ficam no banco (Postgres no Docker, SQLite local e nos testes, via SQLAlchemy).
  O modelo é derivado do banco: no startup e em `POST /admin/retrain`. A troca
  do modelo é atômica (lock), então requisições em andamento não veem estado pela metade.
- **Atualizações sem retreino**, o que dá para fazer sem custo:
  - notas novas → fold-in do colaborativo e perfil de conteúdo calculados na requisição;
  - itens novos → entram no índice de conteúdo na hora.
  O retreino só é necessário para que itens novos entrem na SVD e para atualizar
  as estatísticas de popularidade.
- **Carga idempotente.** A carga só roda com o banco vazio. No Postgres, as
  sequências de id são avançadas depois da carga para que novos usuários e itens
  não colidam com os ids do MovieLens.
- **Validação na borda.** Notas fora de 0,5–5 ou fora do passo de 0,5, gêneros
  inexistentes e ids inválidos retornam 422/404 com mensagem clara.

## 8. Limitações e próximos passos

- O retreino é manual (`POST /admin/retrain`). Em produção, um job agendado ou
  um retreino a cada N novas notas.
- O modelo fica na memória do processo. Com vários workers, cada um treina o
  seu; em escala, o modelo deveria ser salvo em artefato compartilhado.
- O conteúdo usa só gêneros e tags. Sinopses e embeddings de texto (por exemplo,
  sentence-transformers) devem melhorar bastante o cold start.
- A avaliação é offline. Um teste A/B mediria o efeito real.

## Referências

- Cremonesi, P.; Koren, Y.; Turrin, R. *Performance of recommender algorithms on
  top-N recommendation tasks*. RecSys 2010.
- Harper, F. M.; Konstan, J. A. *The MovieLens Datasets: History and Context*.
  ACM TiiS, 2015.
- Burke, R. *Hybrid Recommender Systems: Survey and Experiments*. UMUAI, 2002.
