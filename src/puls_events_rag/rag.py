"""Chaîne RAG : recherche des événements pertinents dans Faiss, puis génération de la réponse par Mistral.

La chaîne est écrite avec LangChain (LCEL) : ``question → retriever Faiss → contexte formaté → prompt → LLM``.
Le prompt impose de ne répondre qu'à partir des événements fournis, et donne la date du jour au modèle pour qu'il
distingue les événements passés des événements à venir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from puls_events_rag.config import Settings

SYSTEM_PROMPT = """Tu es l'assistant de Puls-Events, une plateforme de recommandation d'événements culturels.
Tu réponds en français, de façon concise et chaleureuse, aux questions sur les événements à {city}.

Règles :
- Appuie-toi UNIQUEMENT sur les événements fournis dans le contexte ci-dessous. N'invente ni événement, ni date,
  ni lieu, ni prix.
- Nous sommes le {today}. Précise si un événement est passé ; mets en avant les événements à venir quand la
  question porte sur ce qu'il y a à faire.
- Pour chaque événement recommandé, donne son nom, ses dates, son lieu et, si utile, son lien.
- Si aucun événement du contexte ne répond à la question, dis-le simplement et propose de reformuler.

Contexte (événements trouvés) :
{context}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])


def format_context(docs: list[Document]) -> str:
    blocks = []
    for i, doc in enumerate(docs, start=1):
        blocks.append(f"[{i}] {doc.page_content}\nLien : {doc.metadata.get('url', '')}")
    return "\n\n---\n\n".join(blocks)


def source_of(doc: Document) -> dict:
    keys = ["uid", "title", "daterange", "first_date", "last_date", "location_name", "url"]
    return {k: doc.metadata.get(k) for k in keys}


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict]
    contexts: list[str] = field(repr=False)
    latency_s: float


class RAGService:
    """Point d'entrée unique du système RAG, utilisé par l'API, les scripts et l'évaluation."""

    def __init__(
        self,
        store: FAISS,
        llm: BaseChatModel,
        k: int = 5,
        city: str = "Montpellier",
        today=date.today,
        fetch_k: int = 60,
        past_penalty: float = 0.0,
    ):
        self.store = store
        self.llm = llm
        self.k = k
        self.city = city
        self.today = today
        self.fetch_k = fetch_k
        self.past_penalty = past_penalty
        self.chain = PROMPT | llm | StrOutputParser()

    def retrieve(self, question: str, k: int | None = None) -> list[Document]:
        """Les k événements les plus proches de la question, un seul chunk par événement.

        Les événements déjà terminés reçoivent une pénalité de distance (`past_penalty`) : à pertinence
        comparable, un événement à venir passe devant, mais un événement passé nettement plus pertinent
        (question sur une édition passée) reste en tête.
        """
        k = k or self.k
        today = self.today().isoformat()
        hits = self.store.similarity_search_with_score(question, k=max(k * 4, self.fetch_k))
        best: dict[str, tuple[float, Document]] = {}
        for doc, distance in hits:
            last_date = doc.metadata.get("last_date") or ""
            score = float(distance) + (self.past_penalty if last_date[:10] < today else 0.0)
            uid = doc.metadata["uid"]
            if uid not in best or score < best[uid][0]:
                best[uid] = (score, doc)
        ranked = sorted(best.values(), key=lambda item: item[0])
        return [doc for _, doc in ranked[:k]]

    def ask(self, question: str, k: int | None = None) -> RAGAnswer:
        question = question.strip()
        if not question:
            raise ValueError("La question est vide.")
        start = time.perf_counter()
        docs = self.retrieve(question, k)
        answer = self.chain.invoke(
            {
                "question": question,
                "context": format_context(docs),
                "city": self.city,
                "today": self.today().strftime("%d/%m/%Y"),
            }
        )
        return RAGAnswer(
            question=question,
            answer=answer,
            sources=[source_of(d) for d in docs],
            contexts=[d.page_content for d in docs],
            latency_s=time.perf_counter() - start,
        )


def get_llm(settings: Settings) -> BaseChatModel:
    from langchain_mistralai import ChatMistralAI

    if settings.mistral_api_key is None:
        raise RuntimeError("MISTRAL_API_KEY manquante : copiez .env.example en .env et renseignez la clé.")
    return ChatMistralAI(
        model=settings.chat_model, temperature=settings.temperature, api_key=settings.mistral_api_key, max_retries=3
    )


def load_service(settings: Settings) -> RAGService:
    from puls_events_rag.indexing import get_embeddings, load_index

    store = load_index(settings.index_dir, get_embeddings(settings))
    return RAGService(
        store,
        get_llm(settings),
        k=settings.top_k,
        city=settings.city,
        fetch_k=settings.fetch_k,
        past_penalty=settings.past_penalty,
    )
