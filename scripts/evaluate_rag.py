"""Évaluation du système RAG sur le jeu de test annoté (eval/qa_reference.jsonl).

1. Pose chaque question au système RAG (index Faiss + Mistral) et enregistre réponse, sources et latence.
2. Mesures déterministes : hit@k, rappel@k et MRR sur les événements attendus ; taux de refus hors périmètre.
3. Métriques Ragas, avec Mistral comme juge (questions dans le périmètre uniquement) :
   faithfulness (fidélité au contexte), answer_relevancy (pertinence de la réponse),
   context_precision / context_recall (qualité de la recherche), answer_correctness (accord avec la référence).

Résultats : reports/eval_details.csv (une ligne par question) et reports/eval_summary.json.

Usage :
    uv run python scripts/evaluate_rag.py               # tout
    uv run python scripts/evaluate_rag.py --no-ragas    # sans le juge LLM (plus rapide, moins d'appels)
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from puls_events_rag.config import get_settings
from puls_events_rag.evaluation import QAItem, hit_at_k, is_refusal, load_qa, mean, recall_at_k, reciprocal_rank
from puls_events_rag.rag import RAGService, load_service

ROOT = Path(__file__).resolve().parents[1]


def answer_all(service: RAGService, items: list[QAItem], pause_s: float) -> pd.DataFrame:
    rows = []
    for item in items:
        result = service.ask(item.question)
        retrieved = [s["uid"] for s in result.sources]
        rows.append(
            {
                "id": item.id,
                "category": item.category,
                "question": item.question,
                "reference": item.reference,
                "answer": result.answer,
                "contexts": result.contexts,
                "expected_uids": item.expected_uids,
                "retrieved_uids": retrieved,
                "hit@k": hit_at_k(retrieved, item.expected_uids),
                "recall@k": recall_at_k(retrieved, item.expected_uids),
                "rr": reciprocal_rank(retrieved, item.expected_uids),
                "refusal": is_refusal(result.answer),
                "latency_s": round(result.latency_s, 3),
            }
        )
        print(f"[{item.id}] {result.latency_s:5.2f} s  hit={rows[-1]['hit@k']}  {item.question}")
        time.sleep(pause_s)  # reste sous la limite de débit de l'offre gratuite Mistral
    return pd.DataFrame(rows)


def ragas_scores(df: pd.DataFrame, settings) -> pd.DataFrame:
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_correctness, answer_relevancy, context_precision, context_recall, faithfulness

    from puls_events_rag.indexing import get_embeddings
    from puls_events_rag.rag import get_llm

    # L'API Mistral ne génère qu'une réponse par appel : answer_relevancy génère donc 1 question (et non 3)
    answer_relevancy.strictness = 1

    in_scope = df[df["category"] != "hors_perimetre"]
    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=r.question, response=r.answer, retrieved_contexts=list(r.contexts), reference=r.reference
            )
            for r in in_scope.itertuples()
        ]
    )
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness],
        llm=LangchainLLMWrapper(get_llm(settings.model_copy(update={"temperature": 0.0}))),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings(settings)),
        run_config=RunConfig(max_workers=2, timeout=180, max_retries=5),
        show_progress=True,
    )
    scores = result.to_pandas()
    metric_cols = [c for c in scores.columns if c not in {"user_input", "response", "retrieved_contexts", "reference"}]
    scores = scores[metric_cols]
    scores.index = in_scope.index
    return scores


def summarize(df: pd.DataFrame, metric_cols: list[str], settings) -> dict:
    in_scope = df[df["category"] != "hors_perimetre"]
    out_scope = df[df["category"] == "hors_perimetre"]
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "chat_model": settings.chat_model,
        "embedding_model": settings.embedding_model,
        "top_k": settings.top_k,
        "n_questions": len(df),
        "retrieval": {
            "hit@k": mean(in_scope["hit@k"]),
            "recall@k": mean(in_scope["recall@k"]),
            "mrr": mean(in_scope["rr"]),
        },
        "refusal_rate_out_of_scope": float(out_scope["refusal"].mean()) if len(out_scope) else None,
        "false_refusal_rate_in_scope": float(in_scope["refusal"].mean()) if len(in_scope) else None,
        "latency_s": {"mean": float(df["latency_s"].mean()), "p95": float(df["latency_s"].quantile(0.95))},
        "ragas": {c: mean(in_scope[c]) for c in metric_cols},
        "by_category": {
            cat: {m: mean(g[m]) for m in ["hit@k", "recall@k", *metric_cols]} for cat, g in in_scope.groupby("category")
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qa", type=Path, default=ROOT / "eval" / "qa_reference.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument("--no-ragas", action="store_true", help="ne calcule que les métriques sans juge LLM")
    parser.add_argument("--pause", type=float, default=1.0, help="pause entre deux questions (s)")
    args = parser.parse_args()

    settings = get_settings()
    items = load_qa(args.qa)
    print(f"{len(items)} questions — modèle {settings.chat_model}, k={settings.top_k}")
    df = answer_all(load_service(settings), items, args.pause)

    metric_cols: list[str] = []
    if not args.no_ragas:
        scores = ragas_scores(df, settings)
        metric_cols = list(scores.columns)
        df = df.join(scores)

    args.out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["contexts"]).to_csv(args.out / "eval_details.csv", index=False)
    summary = summarize(df, metric_cols, settings)
    (args.out / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
