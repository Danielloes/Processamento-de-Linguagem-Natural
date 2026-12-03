"""Gera um pôster HTML autônomo a partir de resultados salvos."""

import argparse
import html
import json
import re
from pathlib import Path

BASELINE = "BERTimbau"
RERANKED = "Reranqueado (mMARCO)"
COLORS = {
    "TF-IDF": "tfidf",
    BASELINE: "bert",
    "Híbrida (RRF)": "rrf",
    RERANKED: "rerank",
}


def escape(value):
    return html.escape(str(value), quote=True)


def percent(value):
    return f"{100 * value:.1f}%".replace(".", ",")


def decimal(value):
    return f"{value:.3f}".replace(".", ",")


def metric_rows(cohort, limit):
    slots = cohort["total_consultas"] * limit
    return "".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{percent(scores["precision"])}</td>'
        f'<td>{percent(scores["recall"])}</td><td>{decimal(scores["ndcg"])}</td>'
        f'<td>{scores["hits"]}/{slots}</td></tr>'
        for name, scores in cohort["resumo"].items()
    )


def comparison(cohort, label, limit):
    baseline = cohort["resumo"][BASELINE]
    reranked = cohort["resumo"][RERANKED]
    slots = cohort["total_consultas"] * limit
    maximum = cohort["maximo_acertos"]
    candidates_maximum = cohort["maximo_acertos_candidatos"]
    return (
        f"<p><strong>{label}.</strong> Precision@5 de {percent(reranked['precision'])} "
        f"com reranqueamento ({reranked['hits']}/{slots}) e {percent(baseline['precision'])} "
        f"com BERTimbau ({baseline['hits']}/{slots}). Neste conjunto caberiam até {maximum} "
        f"acertos, dos quais {candidates_maximum} estavam ao alcance do reranqueador.</p>"
    )


def comparison_examples(original, new):
    paragraphs = []
    for cohort, doc_id, label, query_id in (
        (original, 2, "Merenda escolar", "q03"),
        (new, 51, "Veículos de socorro", "q13"),
        (new, 10, "Reagentes para água potável", "q16"),
    ):
        case = next(query for query in cohort["consultas"] if query["id"] == query_id)
        positions = []
        for name in (BASELINE, "Híbrida (RRF)", RERANKED):
            ids = case["metodos"][name]["top5"]
            position = f"{ids.index(doc_id) + 1}º lugar" if doc_id in ids else "fora do Top 5"
            positions.append(f"{escape(name)} ({position})")
        candidate_note = (
            " O ato entrou na lista de candidatos do reranqueador."
            if doc_id in case["candidatos"]
            and doc_id not in case["metodos"][RERANKED]["top5"] else ""
        )
        paragraphs.append(
            f'<p><strong>{label}.</strong> Posição do ato {doc_id} por método. '
            f'{" · ".join(positions)}.{candidate_note}</p>'
        )
    return "".join(paragraphs)


def final_conclusion(new):
    baseline = new["resumo"][BASELINE]["precision"]
    reranked = new["resumo"][RERANKED]["precision"]
    if reranked > baseline:
        comparison_text = "aumentou"
    elif reranked < baseline:
        comparison_text = "reduziu"
    else:
        comparison_text = "manteve"
    return (
        f"Nas consultas novas, o reranqueamento {comparison_text} a Precision@5 em relação "
        f"ao BERTimbau ({percent(reranked)} e {percent(baseline)}, respectivamente). "
        "O resultado é exploratório e depende dos julgamentos de relevância deste corpus."
    )


def explain_examples(queries, documents):
    panels = []
    for query in queries:
        ranks = []
        for method, ranking in query["metodos"].items():
            listing = []
            for doc_id in ranking["top5"]:
                title = escape(documents[str(doc_id)]["titulo"])
                relevant = doc_id in query["relevantes"]
                css = "judge good" if relevant else "judge"
                label = "Relevante" if relevant else "Fora do critério"
                listing.append(f'<li>{title}<span class="{css}">Ato {doc_id} · {label}</span></li>')
            ranks.append(
                f'<div class="rank"><h4>{escape(method)} · {ranking["hits"]}/5</h4>'
                f'<ol>{"".join(listing)}</ol></div>'
            )
        panels.append(
            f'<article data-query="{escape(query["id"])}">'
            f'<h3>{escape(query["consulta"].capitalize())}</h3>'
            f'<p class="muted"><strong>Critério.</strong> {escape(query["criterio"])} '
            f'<strong>Atos relevantes no corpus.</strong> {", ".join(map(str, query["relevantes"]))}.</p>'
            f'<div class="rankings">{"".join(ranks)}</div></article>'
        )
    return "".join(panels)


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, default=directory / "resultados.json")
    parser.add_argument("--saida", type=Path, default=directory / "poster.html")
    args = parser.parse_args()
    template = (directory / "poster.template.html").read_text(encoding="utf-8")
    data = json.loads(args.resultados.read_text(encoding="utf-8"))
    new = data["consultas_novas"]
    groups = (("Consultas originais", data["consultas"]), ("Consultas novas", new["consultas"]))
    queries = data["consultas"] + new["consultas"]
    config = data["configuracao"]
    limit = config["limite_ranking"]
    chart = []
    for name, scores in new["resumo"].items():
        chart.append(
            f'<div class="chart-line"><span>{escape(name)}</span>'
            f'<span class="track" aria-hidden="true"><span class="fill {COLORS[name]}" '
            f'style="width:{100 * scores["precision"]:.5f}%"></span></span>'
            f'<span class="score">{percent(scores["precision"])}</span></div>'
        )
    per_query = []
    options = []
    for label, group in groups:
        group_options = []
        for query in group:
            hit_counts = "".join(f"<td>{row['hits']}/5</td>" for row in query["metodos"].values())
            per_query.append(
                f'<tr><td>{label}</td><th scope="row">{escape(query["consulta"])}</th>{hit_counts}</tr>'
            )
            selected = " selected" if query["id"] == "q03" else ""
            group_options.append(
                f'<option value="{escape(query["id"])}"{selected}>{escape(query["consulta"])}</option>'
            )
        options.append(f'<optgroup label="{label}">{"".join(group_options)}</optgroup>')
    version_text = ", ".join(f"{name} {version}" for name, version in config["versoes"].items())
    reranker = config["reranqueador"]
    replacements = {
        "CORPUS_SIZE": str(data["total_documentos"]),
        "QUERY_SIZE": str(len(queries)),
        "ORIGINAL_SIZE": str(data["total_consultas"]),
        "NEW_SIZE": str(new["total_consultas"]),
        "METHOD_SIZE": str(len(data["resumo"])),
        "CHART": "".join(chart),
        "TABLE_NEW": metric_rows(new, limit),
        "TABLE_ORIGINAL": metric_rows(data, limit),
        "READOUT": (
            comparison(new, "Consultas novas", limit)
            + comparison(data, "Consultas originais", limit)
            + comparison_examples(data, new)
        ),
        "OPTIONS": "".join(options),
        "EXAMPLES": explain_examples(queries, data["documentos"]),
        "PER_QUERY": "".join(per_query),
        "CONCLUSION": escape(final_conclusion(new)),
        "FIGURE": (directory / "figura-unidade3.b64").read_text(encoding="ascii").strip(),
        "ENVIRONMENT": (
            f'{escape(config["modelo"])} (revisão <code>{escape(config["revisao"])}</code>), '
            f'{escape(reranker["modelo"])} (revisão <code>{escape(reranker["revisao"])}</code>). '
            f'Inferência em {escape(config["dispositivo"])}. {escape(version_text)}.'
        ),
    }
    page = re.sub(r"\{\{([A-Z_]+)\}\}", lambda match: replacements[match[1]], template)
    args.saida.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
