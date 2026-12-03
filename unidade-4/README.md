# Mostra Virtual de PLN · Unidade 4

**Busca inteligente em licitações públicas**  
Vitor Hugo Koehler e Daniel Melere Loes  
FURB · Ciência da Computação · Processamento de Linguagem Natural (2026/2) · Prof. Maiko Spiess

## Abrir o pôster

Abra o [pôster em `docs/index.html`](../docs/index.html) em um navegador. O arquivo incorpora seus estilos, gráficos, exemplos e quadro de técnicas. O arquivo pode ser aberto localmente.

## Reproduzir a avaliação

O experimento foi executado com Python 3.14. Em Windows, execute no PowerShell, na pasta extraída.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe avaliar_busca.py
.\.venv\Scripts\python.exe gerar_poster.py --saida ..\docs\index.html
```

A primeira execução baixa cerca de 910 MB de pesos para BERTimbau Base e mMARCO MiniLM. A inferência roda no computador, em CPU e float32. BERTimbau usa lotes de 8 e até 128 tokens por texto. O mMARCO usa lotes de 16 e até 256 tokens para o par consulta e descrição. O maior escore do mMARCO indica a posição mais alta. [BERTimbau Base](https://huggingface.co/neuralmind/bert-base-portuguese-cased) · [mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)

Para reproduzir sem baixar novamente, indique as pastas que contêm os dois modelos nas revisões registradas em `resultados.json`.

```powershell
.\.venv\Scripts\python.exe avaliar_busca.py --modelo-local "caminho\bertimbau" --reranqueador-local "caminho\mmarco-reranker"
```

O arquivo `dados_avaliacao.csv` contém as cinco colunas consumidas pelo experimento. As demais colunas do CSV anterior, incluindo a coluna de assinaturas, foram omitidas dessa cópia. O CSV anterior também é aceito pelo argumento `--csv`. A origem declarada está no notebook de coleta do projeto, que aponta para o Diário Oficial dos Municípios de Santa Catarina. A reprodução começa no CSV consolidado. [Projeto das unidades anteriores](https://github.com/vitor-hk/Processamento-de-Linguagem-Natural)

Os arquivos `consultas.json` e `consultas_novas.json` trazem dois conjuntos de 12 consultas, seus critérios e os identificadores marcados como relevantes. O segundo conjunto foi definido antes de rodar o reranqueador, sem ajuste do modelo ou dos parâmetros com seus resultados. Os rótulos foram produzidos com auxílio de IA e aguardam revisão independente. Os quatro métodos usam os mesmos 66 atos.

O reranqueamento reúne os dez primeiros resultados do TF-IDF e os dez primeiros do BERTimbau. Depois de remover duplicatas, o MiniLM lê cada par de consulta e descrição e reordena os candidatos. O Top 5 dessa lista é avaliado junto aos três métodos já usados. Em `resultados.json` estão os candidatos, os rankings, os tetos de acerto, as métricas por conjunto, as versões e o SHA-256 dos campos avaliados.

## Apresentar em sala

1. Explique o problema usando a consulta sobre merenda escolar. Títulos de editais costumam destacar a modalidade e o número, enquanto o objeto está no texto.
2. Mostre como o TF-IDF recupera por termos, como BERTimbau representa contexto e como o mMARCO reranqueia os candidatos reunidos das duas buscas. O método RRF continua como outra forma de combinar as listas.
3. Na seção **Resultados**, mostre as métricas das consultas novas. Abra **Ver métricas das consultas originais** para comparar os dois grupos. No seletor de consultas, mostre o ato de veículos de socorro, que subiu para o primeiro lugar com o reranqueamento, e o de reagentes para água potável, que saiu do Top 5.
4. Feche com os limites da base, a validação independente pendente e os próximos experimentos.

## Uso auxiliar de IA

O OpenAI Codex (GPT‑6) auxiliou na elaboração do pôster e deste guia, na implementação da avaliação e na definição das consultas e dos julgamentos de relevância a partir dos textos. Os rankings e as métricas foram calculados pelo script em Python. As anotações servem como referência exploratória e precisam de revisão independente para uma avaliação confirmatória.
