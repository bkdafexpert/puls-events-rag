"""API REST du POC : poser une question au système RAG, reconstruire l'index.

Le système RAG (index Faiss + client Mistral) est chargé une seule fois au démarrage et partagé par les requêtes.
Documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from puls_events_rag.config import Settings, get_settings
from puls_events_rag.pipeline import rebuild
from puls_events_rag.rag import RAGService, load_service

logger = logging.getLogger("puls_events_rag.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["Quels concerts de jazz à Montpellier ?"])
    k: int | None = Field(default=None, ge=1, le=10, description="Nombre d'événements à récupérer (défaut : 5)")


class Source(BaseModel):
    uid: str
    title: str
    daterange: str | None = None
    first_date: str | None = None
    last_date: str | None = None
    location_name: str | None = None
    url: str | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    latency_s: float


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    n_vectors: int | None = None
    chat_model: str
    embedding_model: str
    detail: str | None = None


class RebuildResponse(BaseModel):
    events: int
    chunks: int
    index_dir: str


def create_app(settings: Settings | None = None, loader: Callable[[Settings], RAGService] = load_service) -> FastAPI:
    settings = settings or get_settings()
    lock = threading.Lock()

    def load(app: FastAPI) -> None:
        try:
            app.state.service = loader(settings)
            app.state.error = None
        except Exception as exc:  # l'API démarre quand même : /health explique ce qui manque
            logger.warning("Système RAG non chargé : %s", exc)
            app.state.service, app.state.error = None, str(exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load(app)
        yield

    app = FastAPI(
        title="Puls-Events — assistant RAG",
        description="POC de chatbot de recommandation d'événements culturels (LangChain, Mistral, Faiss).",
        version="0.1.0",
        lifespan=lifespan,
    )

    def service_or_503(request: Request) -> RAGService:
        service = request.app.state.service
        if service is None:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, f"Système RAG indisponible : {request.app.state.error}"
            )
        return service

    @app.get("/health", response_model=HealthResponse, summary="État du service")
    def health(request: Request) -> HealthResponse:
        service = request.app.state.service
        return HealthResponse(
            status="ok" if service else "degraded",
            index_loaded=service is not None,
            n_vectors=service.store.index.ntotal if service else None,
            chat_model=settings.chat_model,
            embedding_model=settings.embedding_model,
            detail=request.app.state.error,
        )

    @app.post("/ask", response_model=AskResponse, summary="Poser une question sur les événements")
    def ask(payload: AskRequest, request: Request) -> AskResponse:
        """Recherche les événements les plus proches de la question dans Faiss et génère une réponse avec Mistral.

        La réponse liste les événements utilisés (`sources`) pour pouvoir vérifier ce que dit le modèle.
        """
        service = service_or_503(request)
        try:
            result = service.ask(payload.question, k=payload.k)
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except Exception as exc:
            logger.exception("Erreur pendant la génération")
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Erreur du modèle de langage, réessayez.") from exc
        return AskResponse(
            question=result.question,
            answer=result.answer,
            sources=[Source(**s) for s in result.sources],
            latency_s=round(result.latency_s, 3),
        )

    @app.post("/rebuild", response_model=RebuildResponse, summary="Reconstruire la base vectorielle")
    def rebuild_index(
        request: Request,
        fetch: bool = Query(False, description="Retélécharger les événements OpenAgenda avant d'indexer"),
        x_rebuild_token: str | None = Header(None, description="Jeton défini par REBUILD_TOKEN"),
    ) -> RebuildResponse:
        """Reconstruit l'index Faiss (et recharge le système RAG). Route protégée par le jeton `REBUILD_TOKEN`."""
        expected = settings.rebuild_token.get_secret_value() if settings.rebuild_token else None
        if not expected:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Reconstruction désactivée : REBUILD_TOKEN non défini.")
        if not x_rebuild_token or not secrets.compare_digest(x_rebuild_token, expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Jeton de reconstruction invalide.")
        if not lock.acquire(blocking=False):
            raise HTTPException(status.HTTP_409_CONFLICT, "Une reconstruction est déjà en cours.")
        try:
            stats = rebuild(fetch=fetch, settings=settings)
            load(request.app)
        finally:
            lock.release()
        return RebuildResponse(**stats)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("puls_events_rag.api:app", host="0.0.0.0", port=8000)  # noqa: S104 (dans le conteneur)
