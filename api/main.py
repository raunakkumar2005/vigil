"""FastAPI application."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Path, Query, Request, Response, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, contains_eager, sessionmaker

from api.auth import COOKIE, Login, LoginLimiter, check_origin, current_user, revoke_session, sign_in, valid_key
from api.config import Settings
from api.dashboard import feed, preview, stream_changes
from api.models import ModelVersion, ReplayReport, Review, Transaction
from api.schemas import (
    FeedOut, ModelOut, PolicyPreview, ReplayMetrics, ReviewOut, ReviewPage, ReviewResolution, ScoreOut,
    TransactionIn, TransactionOut,
)
from api.scoring import PayloadConflict, ScoringService
from vigil.features import HISTORY_WINDOW_SECONDS


def get_session(request: Request):
    with request.app.state.sessions() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
TransactionID = Annotated[int, Path(ge=0, lt=2**63)]


def create_app(settings=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        engine = create_engine(settings.database_url, pool_size=10, pool_pre_ping=True)
        try:
            app.state.sessions = sessionmaker(engine, expire_on_commit=False)
            app.state.scoring = ScoringService(settings.artifact_dir, settings.review_sample_rate)
            with app.state.sessions() as session:
                app.state.scoring.register(session)
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Vigil", version="0.1.0", lifespan=lifespan)
    router = APIRouter()
    limiter = LoginLimiter()

    def require_user(request: Request, session: SessionDep):
        username = current_user(request, session)
        if not username:
            raise HTTPException(401, "Sign in to continue")
        return username

    def require_admin(username=Depends(require_user)):
        if username != "admin":
            raise HTTPException(403, "Admin access required")

    def require_key(request: Request):
        if not valid_key(request, settings.api_key):
            raise HTTPException(401, "A valid API key is required")

    @router.post("/session")
    def login(body: Login, request: Request, response: Response, session: SessionDep):
        return sign_in(body, request, response, session, settings, limiter)

    @router.get("/session")
    def whoami(username=Depends(require_user)):
        return {"username": username, "role": username}

    @router.delete("/session", status_code=204)
    def logout(request: Request, session: SessionDep):
        check_origin(request)
        revoke_session(request, session)
        session.commit()
        response = Response(status_code=204)
        response.delete_cookie(COOKIE, secure=settings.secure_cookie, httponly=True, samesite="strict")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # The default body echoes inputs, which fails for NaN and repeats payment data.
        return JSONResponse(status_code=422, content={
            "detail": [{key: item[key] for key in ("type", "loc", "msg")} for item in error.errors()]
        })

    @router.get("/health")
    def health(session: SessionDep):
        session.execute(text("SELECT 1"))
        return {"status": "ok"}

    @router.get("/model", response_model=ModelOut)
    def model(request: Request, session: SessionDep):
        if not valid_key(request, settings.api_key):
            require_user(request, session)
        return session.get(ModelVersion, request.app.state.scoring.version)

    @router.post("/v1/score", response_model=ScoreOut, status_code=201, dependencies=[Depends(require_key)])
    @router.post(
        "/transactions/score", response_model=ScoreOut, status_code=201,
        dependencies=[Depends(require_key)],
        responses={
            200: {"model": ScoreOut, "description": "Already scored; the stored result"},
            409: {"description": "Transaction ID reused with different contents"},
        },
    )
    def score(body: TransactionIn, request: Request, response: Response, session: SessionDep):
        try:
            transaction, created = request.app.state.scoring.score(
                session, body.model_dump(exclude_none=True)
            )
        except PayloadConflict:
            raise HTTPException(409, "Transaction ID already used with different contents") from None
        if not created:
            response.status_code = 200
        return transaction

    @router.get("/transactions", response_model=FeedOut, dependencies=[Depends(require_user)])
    def list_transactions(session: SessionDep, limit: Annotated[int, Query(ge=1, le=200)] = 50):
        return feed(session, limit)

    @router.get("/transactions/{transaction_id}", response_model=TransactionOut, dependencies=[Depends(require_user)])
    def get_transaction(transaction_id: TransactionID, session: SessionDep):
        transaction = session.get(Transaction, transaction_id)
        if transaction is None:
            raise HTTPException(404, "Transaction not found")
        return transaction

    @router.get("/transactions/{transaction_id}/history", response_model=list[ScoreOut], dependencies=[Depends(require_user)])
    def get_history(transaction_id: TransactionID, session: SessionDep):
        transaction = get_transaction(transaction_id, session)
        if transaction.card_key is None:
            return []
        return session.scalars(select(Transaction).where(
            Transaction.card_key == transaction.card_key,
            Transaction.transaction_dt >= transaction.transaction_dt - HISTORY_WINDOW_SECONDS,
            Transaction.transaction_dt < transaction.transaction_dt,
        ).order_by(Transaction.transaction_dt.desc(), Transaction.transaction_id.desc()).limit(20)).all()

    @router.get("/reviews", response_model=ReviewPage, dependencies=[Depends(require_user)])
    def list_reviews(
        session: SessionDep,
        status: Literal["pending", "resolved"] = "pending",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0, lt=2**63)] = 0,
    ):
        """Pending cases by expected loss, or resolved cases by most recent."""
        if status == "pending":
            condition, order = Review.outcome.is_(None), Review.expected_loss.desc()
        else:
            condition, order = Review.outcome.is_not(None), Review.resolved_at.desc()
        items = session.scalars(
            select(Review).join(Review.transaction).options(contains_eager(Review.transaction))
            .where(condition).order_by(order, Review.transaction_id).limit(limit).offset(offset)
        ).all()
        total = session.scalar(select(func.count()).select_from(Review).where(condition))
        return {"total": total, "items": items}

    @router.post("/reviews/{transaction_id}/resolve", response_model=ReviewOut)
    def resolve_review(transaction_id: TransactionID, body: ReviewResolution, request: Request, session: SessionDep,
                       username=Depends(require_user)):
        check_origin(request)
        # A single conditional update lets only one of two simultaneous reviewers win.
        review = session.scalar(
            update(Review)
            .where(Review.transaction_id == transaction_id, Review.outcome.is_(None))
            .values(outcome=body.outcome, note=body.note, resolved_at=func.now(), resolved_by=username)
            .returning(Review)
        )
        if review is None:
            if session.get(Review, transaction_id) is None:
                raise HTTPException(404, "Review not found")
            raise HTTPException(409, "Review already resolved")
        session.commit()
        return review

    @router.get("/performance", dependencies=[Depends(require_user)])
    def performance(request: Request, session: SessionDep):
        version = request.app.state.scoring.version
        report = session.get(ReplayReport, version)
        offline = session.get(ModelVersion, version).metrics.get("test_winner")
        return {"held_out": offline, "replay": report.metrics if report else None,
                "recorded_at": report.recorded_at if report else None}

    @router.put("/replay-reports/{version}", status_code=204, dependencies=[Depends(require_key)])
    def record_replay(version: str, body: ReplayMetrics, session: SessionDep):
        if session.get(ModelVersion, version) is None:
            raise HTTPException(404, "Model version not found")
        metrics = body.model_dump(mode="json")
        session.execute(insert(ReplayReport).values(model_version=version, metrics=metrics)
                        .on_conflict_do_update(index_elements=[ReplayReport.model_version],
                                              set_={"metrics": metrics, "recorded_at": func.now()}))
        session.commit()

    @router.post("/policy/preview", dependencies=[Depends(require_admin)])
    def policy_preview(body: PolicyPreview, request: Request, session: SessionDep):
        return preview(session, request.app.state.scoring.version, body)

    @router.get("/models", response_model=list[ModelOut], dependencies=[Depends(require_admin)])
    def model_versions(session: SessionDep):
        return session.scalars(select(ModelVersion).order_by(ModelVersion.first_loaded_at.desc())).all()

    @router.websocket("/live")
    async def live(websocket: WebSocket):
        await stream_changes(websocket)

    app.include_router(router)
    app.include_router(router, prefix="/api", include_in_schema=False)
    if settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="dashboard")
    return app


app = create_app()
