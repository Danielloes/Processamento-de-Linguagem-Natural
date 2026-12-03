# Busca inteligente em licitações públicas

![Mostra Virtual de PLN da FURB. Busca inteligente em licitações públicas de Blumenau. Nas consultas novas, a Precision@5 foi 23,3% com BERTimbau e 28,3% com reranqueamento.](docs/banner-pln.png)

**Equipe:** Vitor Hugo Koehler e Daniel Melere Loes  
**Disciplina:** Processamento de Linguagem Natural (2026/2) · Prof. Maiko Spiess · FURB

O projeto usa textos de licitações de Blumenau para comparar métodos de recuperação de informação. Na Unidade 4, avaliamos TF-IDF, BERTimbau, busca híbrida com Reciprocal Rank Fusion (RRF) e reranqueamento com mMARCO MiniLM sobre 66 atos e 24 consultas.

## Abrir o pôster

Baixe ou clone o repositório e abra [`docs/index.html`](docs/index.html) em um navegador. O pôster já inclui as métricas, o quadro de técnicas e o seletor com as 24 consultas avaliadas. A apresentação do HTML funciona sem instalar Python ou baixar os modelos.

## Executar a avaliação no Windows

Use Python 3.14. No PowerShell, execute os comandos na raiz da branch `unidade-4-mostra-virtual`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\unidade-4\requirements.txt
.\.venv\Scripts\python.exe .\unidade-4\avaliar_busca.py
.\.venv\Scripts\python.exe .\unidade-4\gerar_poster.py --saida .\docs\index.html
```

A primeira execução baixa cerca de 910 MB de pesos para BERTimbau Base e mMARCO MiniLM. A inferência é local em CPU. O avaliador grava `unidade-4/resultados.json`, e o último comando monta o pôster a partir desse arquivo. Para usar modelos baixados, passe as pastas das revisões indicadas no JSON a `--modelo-local` e `--reranqueador-local`.

## Método e resultados

1. TF-IDF e BERTimbau geram rankings por similaridade do cosseno. A busca híbrida combina suas posições por RRF.
2. Para o reranqueamento, os dez primeiros resultados de TF-IDF e os dez primeiros de BERTimbau são reunidos e deduplicados. O mMARCO lê a consulta junto à descrição de cada candidato e os ordena por relevância.
3. Comparamos os cinco primeiros de cada método com os atos marcados como relevantes. Os grupos de consultas originais e novas têm 12 consultas cada.

| Método | Precision@5 · originais | Precision@5 · novas |
| --- | ---: | ---: |
| TF-IDF | 31,7% | 21,7% |
| BERTimbau | 36,7% | 23,3% |
| Híbrida (RRF) | 36,7% | 26,7% |
| **Reranqueado (mMARCO)** | **46,7%** | **28,3%** |

Nas consultas novas, o reranqueamento recuperou 17 acertos em 60 posições. BERTimbau recuperou 14, e RRF, 16. Os resultados são exploratórios. Os rótulos foram definidos com auxílio de IA e aguardam revisão independente.

## Arquivos

| Arquivo ou pasta | Conteúdo |
| --- | --- |
| [`docs/index.html`](docs/index.html) | Pôster digital autônomo da Mostra Virtual. |
| [`unidade-4/avaliar_busca.py`](unidade-4/avaliar_busca.py) | Execução dos quatro métodos e cálculo das métricas. |
| [`unidade-4/consultas.json`](unidade-4/consultas.json) e [`consultas_novas.json`](unidade-4/consultas_novas.json) | Consultas, critérios e IDs relevantes de cada grupo. |
| [`unidade-4/dados_avaliacao.csv`](unidade-4/dados_avaliacao.csv) | Campos do CSV consolidado usados na avaliação. |
| [`unidade-4/resultados.json`](unidade-4/resultados.json) | Rankings, candidatos, métricas por grupo e versões dos modelos. |
| [`unidade-4/README.md`](unidade-4/README.md) | Detalhes da reprodução e roteiro para apresentar os resultados. |
| [`extracao_licitacoes.ipynb`](extracao_licitacoes.ipynb) e [`licitacoes_blumenau.csv`](licitacoes_blumenau.csv) | Coleta do DOM/SC e base consolidada das etapas anteriores. |
| [`trabalho_unidade_3_pln_licitacoes.ipynb`](trabalho_unidade_3_pln_licitacoes.ipynb) | Comparações anteriores de BoW, TF-IDF, Word2Vec e BERTimbau, com clusterização, busca, classificação e análise de entidades. |

Para reproduzir a Unidade 3, abra o notebook no Colab ou Jupyter com o CSV original na mesma pasta. No Colab, o notebook também permite selecionar o CSV quando for executado.

## Referências e uso auxiliar de IA

- A coleta parte do Diário Oficial dos Municípios de Santa Catarina. A Unidade 4 avalia o CSV consolidado do projeto. [DOM/SC](https://diariomunicipal.sc.gov.br/)
- Os dois modelos utilizados no processamento são o BERTimbau Base e o mMARCO MiniLM. [BERTimbau Base](https://huggingface.co/neuralmind/bert-base-portuguese-cased) · [mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
- O OpenAI Codex (GPT‑6) auxiliou a programação, a documentação, o pôster e a elaboração das consultas e dos rótulos de relevância.
