"""Reproduz o experimento de recuperação de informação da Unidade 4."""

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODEL = "neuralmind/bert-base-portuguese-cased"
REVISION = "94d69c95f98f7d5b2a8700c420230ae10def0baa"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
RERANKER_METHOD = "Reranqueado (mMARCO)"
LIMIT = 5
CANDIDATES_PER_METHOD = 10
RRF_CONSTANT = 60
MAX_TOKENS = 128
BATCH_SIZE = 8
RERANKER_MAX_TOKENS = 256
RERANKER_BATCH_SIZE = 16
FIELDS = ("id", "titulo", "modalidade", "informacao", "tokens_sem_stopwords")


def load_corpus(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colunas ausentes no CSV: {', '.join(sorted(missing))}")
        rows = [{field: row[field] for field in FIELDS} for row in reader]
    for row in rows:
        row["id"] = int(row["id"])
    rows.sort(key=lambda row: row["id"])
    if len(rows) < LIMIT or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("O corpus precisa de pelo menos cinco documentos com IDs únicos.")
    return rows


def lexical_scores(corpus, queries):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
    texts = [" ".join(ast.literal_eval(row["tokens_sem_stopwords"])) for row in corpus]
    indexed = vectorizer.fit_transform(texts)
    return cosine_similarity(vectorizer.transform(queries), indexed)


def contextual_scores(corpus, queries, local_model):
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    source = str(local_model) if local_model else MODEL
    identity = {} if local_model else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, do_lower_case=False, **identity)
    model = AutoModel.from_pretrained(source, use_safetensors=False, **identity).eval()
    embeddings = []
    texts = [row["informacao"] for row in corpus] + queries
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                texts[start:start + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            embeddings.append(pooled.numpy())
    embeddings = np.concatenate(embeddings)
    return cosine_similarity(embeddings[len(corpus):], embeddings[:len(corpus)])


def evaluate_ranking(top_ids, relevant):
    hits = np.array([document in relevant for document in top_ids])
    discount = 1 / np.log2(np.arange(2, LIMIT + 2))
    ideal = discount[:min(len(relevant), LIMIT)].sum()
    return {
        "hits": int(hits.sum()),
        "precision": float(hits.mean()),
        "recall": float(hits.sum() / len(relevant)),
        "ndcg": float((hits * discount).sum() / ideal),
    }


def rerank_candidates(corpus, queries, candidates, local_model):
    source = str(local_model.resolve()) if local_model else RERANKER
    identity = {} if local_model else {"revision": RERANKER_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **identity)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, use_safetensors=True, **identity
    ).eval()
    pairs = [(query_index, document_index)
             for query_index, positions in enumerate(candidates)
             for document_index in positions]
    scores = np.full((len(queries), len(corpus)), -np.inf)
    with torch.inference_mode():
        for start in range(0, len(pairs), RERANKER_BATCH_SIZE):
            batch_pairs = pairs[start:start + RERANKER_BATCH_SIZE]
            batch = tokenizer(
                [queries[index] for index, _ in batch_pairs],
                [corpus[index]["informacao"] for _, index in batch_pairs],
                padding=True,
                truncation=True,
                max_length=RERANKER_MAX_TOKENS,
                return_tensors="pt",
            )
            logits = model(**batch).logits.squeeze(-1).numpy()
            if logits.shape != (len(batch_pairs),) or not np.isfinite(logits).all():
                raise ValueError("O reranqueador precisa produzir um escore válido por par.")
            query_indices, document_indices = zip(*batch_pairs)
            scores[query_indices, document_indices] = logits
    return scores


def read_queries(path, documents):
    queries = json.loads(path.read_text(encoding="utf-8"))
    if not queries or len({query["id"] for query in queries}) != len(queries):
        raise ValueError(f"Forneça consultas com identificadores únicos em {path.name}.")
    for query in queries:
        relevant = set(query["relevantes"])
        if not relevant or relevant - documents.keys():
            raise ValueError(f"Referência de relevância inválida em {query['id']}.")
    return queries


def summarize(queries):
    summary = {}
    for method in queries[0]["metodos"]:
        results = [query["metodos"][method] for query in queries]
        summary[method] = {
            metric: float(np.mean([result[metric] for result in results]))
            for metric in ("precision", "recall", "ndcg")
        }
        summary[method]["hits"] = sum(result["hits"] for result in results)
    return {
        "total_consultas": len(queries),
        "resumo": summary,
        "consultas": queries,
        "maximo_acertos": sum(min(LIMIT, len(set(q["relevantes"]))) for q in queries),
        "maximo_acertos_candidatos": sum(
            min(LIMIT, len(set(q["relevantes"]) & set(q["candidatos"]))) for q in queries
        ),
        "media_candidatos": float(np.mean([len(q["candidatos"]) for q in queries])),
    }


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=directory / "dados_avaliacao.csv")
    parser.add_argument("--consultas", type=Path, help="Substitui as consultas originais.")
    parser.add_argument("--consultas-novas", type=Path, help="Arquivo de um segundo conjunto.")
    parser.add_argument("--modelo-local", type=Path)
    parser.add_argument("--reranqueador-local", type=Path)
    parser.add_argument("--saida", type=Path, default=directory / "resultados.json")
    args = parser.parse_args()

    corpus = load_corpus(args.csv)
    documents = {row["id"]: row for row in corpus}
    original = read_queries(args.consultas or directory / "consultas.json", documents)
    new_path = args.consultas_novas
    if new_path is None and args.consultas is None:
        new_path = directory / "consultas_novas.json"
    new = read_queries(new_path, documents) if new_path else []
    queries = original + new
    if len({query["id"] for query in queries}) != len(queries):
        raise ValueError("Os identificadores precisam ser distintos entre os conjuntos.")
    texts = [query["consulta"] for query in queries]

    print(f"Avaliando {len(queries)} consultas em {len(corpus)} documentos.", flush=True)
    lexical = lexical_scores(corpus, texts)
    print("TF-IDF concluído. Executando BERTimbau em CPU.", flush=True)
    contextual = contextual_scores(corpus, texts, args.modelo_local)
    lexical_positions = rankdata(-lexical, axis=1)
    contextual_positions = rankdata(-contextual, axis=1)
    rankings = {
        "TF-IDF": lexical,
        "BERTimbau": contextual,
        "Híbrida (RRF)": 1 / (RRF_CONSTANT + lexical_positions)
        + 1 / (RRF_CONSTANT + contextual_positions),
    }

    lexical_top = np.argsort(-lexical, axis=1, kind="stable")[:, :CANDIDATES_PER_METHOD]
    contextual_top = np.argsort(-contextual, axis=1, kind="stable")[:, :CANDIDATES_PER_METHOD]
    candidates = [np.union1d(lex, ctx) for lex, ctx in zip(lexical_top, contextual_top)]
    pair_count = sum(len(positions) for positions in candidates)
    print(f"Recuperação concluída. Reranqueando {pair_count} pares em CPU.", flush=True)
    rankings[RERANKER_METHOD] = rerank_candidates(
        corpus, texts, candidates, args.reranqueador_local
    )

    for index, query in enumerate(queries):
        query["candidatos"] = [corpus[position]["id"] for position in candidates[index]]
        query["metodos"] = {}
        for name, scores in rankings.items():
            positions = np.argsort(-scores[index], kind="stable")[:LIMIT]
            ids = [corpus[position]["id"] for position in positions]
            query["metodos"][name] = {
                "top5": ids,
                **evaluate_ranking(ids, set(query["relevantes"])),
            }
    payload = {
        "configuracao": {
            "modelo": MODEL,
            "revisao": REVISION,
            "modelo_local": bool(args.modelo_local),
            "dispositivo": "CPU",
            "precisao": "float32",
            "limite_tokens": MAX_TOKENS,
            "lote": BATCH_SIZE,
            "constante_rrf": RRF_CONSTANT,
            "limite_ranking": LIMIT,
            "reranqueador": {
                "modelo": RERANKER,
                "revisao": RERANKER_REVISION,
                "modelo_local": bool(args.reranqueador_local),
                "candidatos_por_metodo": CANDIDATES_PER_METHOD,
                "limite_tokens": RERANKER_MAX_TOKENS,
                "lote": RERANKER_BATCH_SIZE,
            },
            "versoes": {
                "python": platform.python_version(),
                **{name: importlib.metadata.version(name) for name in
                   ("numpy", "torch", "scipy", "transformers", "scikit-learn")},
            },
            "sha256_campos_avaliados": hashlib.sha256(
                json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
        },
        "total_documentos": len(corpus),
        **summarize(original),
        "documentos": {
            key: {field: row[field] for field in ("titulo", "modalidade")}
            for key, row in documents.items()
        },
    }
    if new:
        payload["consultas_novas"] = summarize(new)
    args.saida.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    print("Consultas originais", flush=True)
    print(json.dumps(payload["resumo"], ensure_ascii=False, indent=2), flush=True)
    if new:
        print("Consultas novas", flush=True)
        print(json.dumps(payload["consultas_novas"]["resumo"], ensure_ascii=False, indent=2),
              flush=True)


if __name__ == "__main__":
    main()
