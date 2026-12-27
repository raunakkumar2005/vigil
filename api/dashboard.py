"""Queries shared by the live dashboard routes."""

import asyncio

from fastapi import HTTPException, WebSocketDisconnect
from sqlalchemy import case, func, select
from starlette.concurrency import run_in_threadpool

from api.auth import check_origin, current_user
from api.models import ModelVersion, ReplayReport, Review, Transaction
from vigil.evaluation import CostPolicy


def feed(session, limit):
    counts = dict(session.execute(
        select(Transaction.decision, func.count()).group_by(Transaction.decision)
    ).all())
    pending = session.scalar(select(func.count()).select_from(Review).where(Review.outcome.is_(None)))
    items = session.scalars(select(Transaction).order_by(
        Transaction.scored_at.desc(), Transaction.transaction_id.desc(),
    ).limit(limit)).all()
    return {"items": items, "counts": counts, "pending": pending}


def preview(session, version, thresholds):
    model = session.get(ModelVersion, version)
    assumptions = model.metrics.get("cost_assumptions", CostPolicy().assumptions())
    probability = Transaction.fraud_probability
    block = probability >= thresholds.block_at
    review = (probability >= thresholds.review_at) & ~block
    approve = ~(block | review)
    expected_cost = case(
        (block, (1 - probability) * assumptions["legitimate_block_cost"]),
        (review, assumptions["review_cost"]),
        else_=probability * Transaction.amount,
    )
    approved, reviewed, blocked, cost, baseline = session.execute(select(
        func.count().filter(approve), func.count().filter(review), func.count().filter(block),
        func.coalesce(func.sum(expected_cost), 0),
        func.coalesce(func.sum(probability * Transaction.amount), 0),
    ).where(Transaction.model_version == version)).one()
    return {"counts": {"approve": approved, "review": reviewed, "block": blocked},
            "expected_cost": cost, "approve_all_cost": baseline, "assumptions": assumptions}


def live_revision(websocket):
    with websocket.app.state.sessions() as session:
        if not current_user(websocket, session):
            return None
        latest_transaction = session.execute(select(Transaction.scored_at, Transaction.transaction_id)
            .order_by(Transaction.scored_at.desc(), Transaction.transaction_id.desc()).limit(1)).first()
        latest_review = session.scalar(select(Review.resolved_at).where(Review.resolved_at.is_not(None))
            .order_by(Review.resolved_at.desc()).limit(1))
        latest_report = session.scalar(select(func.max(ReplayReport.recorded_at)))
        return (latest_transaction, latest_review, latest_report)


async def stream_changes(websocket):
    try:
        check_origin(websocket)
    except HTTPException:
        await websocket.close(1008)
        return
    revision = await run_in_threadpool(live_revision, websocket)
    if revision is None:
        await websocket.close(1008)
        return
    await websocket.accept()
    try:
        await websocket.send_json({"type": "refresh"})
        ticks = 0
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=2)
                if message["type"] == "websocket.disconnect":
                    return
                await websocket.close(1008)
                return
            except TimeoutError:
                pass
            updated = await run_in_threadpool(live_revision, websocket)
            if updated is None:
                await websocket.close(1008)
                return
            ticks += 1
            # Periodically refresh even if a late commit falls behind the latest timestamp.
            if updated != revision or ticks == 10:
                await websocket.send_json({"type": "refresh"})
                revision = updated
                ticks = 0
    except (WebSocketDisconnect, OSError):
        return
