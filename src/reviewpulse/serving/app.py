"""Recommendation API (spec 05, API-01..03).

Importing this module never reads the champion pointer or loads a model (C-08):
loading happens in the FastAPI lifespan. The service serves exactly the release it
loaded at startup; promoting a new champion takes effect only after a restart (C-07).
Recommendations go through the same rank() used by offline evaluation.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from reviewpulse import paths
from reviewpulse.monitoring.events import EVENTS_DB, EventStore
from reviewpulse.registry.state import RegistryError, read_champion
from reviewpulse.release.loader import BundleInvalid, LoadedRelease, load_release

log = logging.getLogger("reviewpulse.api")

RUNTIME_CONFIG = "configs/runtime.yaml"
RECOMMEND_PATH = "/v1/recommend"
CONTRACT_MAX_TOP_K = 50
LOAD_REASONS = {"USER_KEY_UNAVAILABLE", "SMOKE_FAILED"}  # anything else -> BUNDLE_INVALID


def load_runtime() -> dict[str, Any]:
    path = paths.resolve(RUNTIME_CONFIG)
    raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("runtime") or {}
    max_top_k = int(raw.get("max_top_k", CONTRACT_MAX_TOP_K))
    if not 1 <= max_top_k <= CONTRACT_MAX_TOP_K:
        raise ValueError(f"runtime.max_top_k must be within 1..{CONTRACT_MAX_TOP_K}")
    return {
        "max_top_k": max_top_k,
        "min_events": int(raw.get("min_events", 20)),
        "host": str(raw.get("host", "127.0.0.1")),
        "port": int(raw.get("port", 8000)),
    }


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    user_id: str = Field(min_length=1, max_length=128)
    top_k: int

    @field_validator("user_id")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("user_id must not be blank")
        return v.strip()


class ApiException(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class ServiceState:
    release: LoadedRelease | None = None  # set once at startup, never swapped
    reason: str = "LOADING"  # why there is no release yet; meaningless once loaded

    def readiness(self) -> dict[str, Any]:
        release = self.release
        return {
            "ready": release is not None,
            "loaded_release_id": release.release_id if release else None,
            "reason": None if release else self.reason,
        }


def load_champion_into(state: ServiceState) -> None:
    """Load exactly the release the champion pointer names; never fall back to another."""
    try:
        release_id = read_champion().release_id
        if release_id is None:
            state.reason = "NO_CHAMPION"
            return
        state.release = load_release(release_id)
        log.info("loaded champion %s", release_id)
    except RegistryError as exc:
        state.reason = "REGISTRY_INVALID"
        log.warning("champion registry is unusable: %s", exc)
    except BundleInvalid as exc:
        state.reason = exc.reason if exc.reason in LOAD_REASONS else "BUNDLE_INVALID"
        log.warning("champion %s failed to load: %s", release_id, exc.reason)


def _error(request: Request, status: int, code: str, message: str) -> JSONResponse:
    rid = getattr(request.state, "request_id", None) or str(uuid.uuid4())  # other paths have none
    body = {"request_id": rid, "error": {"code": code, "message": message}}
    return JSONResponse(status_code=status, content=body)


def create_app(background_load: bool = False, events: EventStore | None = None) -> FastAPI:
    state = ServiceState()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.max_top_k = load_runtime()["max_top_k"]
        app.state.events = events or EventStore(paths.resolve(EVENTS_DB))
        if background_load:
            # /health answers while the bundle loads; /ready reports LOADING meanwhile
            app.state.load_task = asyncio.create_task(asyncio.to_thread(load_champion_into, state))
        else:
            load_champion_into(state)
        yield

    app = FastAPI(title="ReviewPulse Recommendation API", version="1.2.0", lifespan=lifespan)
    app.state.service = state

    @app.middleware("http")
    async def recommend_events(request: Request, call_next):
        if request.url.path != RECOMMEND_PATH:
            return await call_next(request)
        # one reference per request: the response and the event name the same release
        release = state.release
        request.state.release = release
        request.state.request_id = str(uuid.uuid4())
        request.state.result = None  # set by recommend() on success
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error in %s", RECOMMEND_PATH)
            response = _error(request, 500, "INTERNAL_ERROR", "internal error")
        latency_ms = (time.perf_counter() - start) * 1000.0
        is_demo = request.headers.get("X-RP-Source") == "synthetic_demo"
        result = request.state.result
        app.state.events.write(
            {
                "loaded_release_id": release.release_id if release else None,
                "source": "synthetic_demo" if is_demo else "api",
                "http_status": response.status_code,
                "latency_ms": latency_ms,
                "fallback_used": result.fallback if result else None,
                "returned_item_count": len(result.item_ids) if result else None,
            }
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError):
        # never echo the request body: it may contain the raw user_id
        fields = sorted(
            {".".join(str(p) for p in e.get("loc", ())[1:]) or "body" for e in exc.errors()}
        )
        return _error(request, 422, "INVALID_ARGUMENT", f"invalid fields: {', '.join(fields)}")

    @app.exception_handler(ApiException)
    async def _api_error(request: Request, exc: ApiException):
        return _error(request, exc.status, exc.code, exc.message)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        body = state.readiness()
        return JSONResponse(status_code=200 if body["ready"] else 503, content=body)

    @app.post(RECOMMEND_PATH)
    def recommend(body: RecommendRequest, request: Request) -> dict[str, Any]:
        max_top_k = request.app.state.max_top_k
        if not 1 <= body.top_k <= max_top_k:
            raise ApiException(422, "INVALID_ARGUMENT", f"top_k must be within 1..{max_top_k}")
        release = request.state.release
        if release is None:
            raise ApiException(503, "MODEL_NOT_READY", f"no release loaded ({state.reason})")
        result = release.recommend_key(release.keyer(body.user_id), body.top_k)
        request.state.result = result
        ranked = enumerate(zip(result.item_ids, result.scores, strict=True), start=1)
        return {
            "request_id": request.state.request_id,
            "loaded_release_id": release.release_id,
            "items": [{"item_id": i, "rank": r, "score": s} for r, (i, s) in ranked],
            "fallback_used": result.fallback,
            "fusion_used": False,
            "candidate_count": result.candidate_count,
            "empty_reason": None if result.item_ids else "NO_CANDIDATES",
        }

    return app


app = create_app(background_load=True)
