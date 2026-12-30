from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.admin import require_admin
from app.bandit.dashboard import compute_dashboard_stats
from app.db import get_db
from app.models import Batch

router = APIRouter(prefix="/api/admin/dashboard", tags=["dashboard"], dependencies=[Depends(require_admin)])


class FreezeRoundRequest(BaseModel):
    batch_id: int
    round_number: int | None = None


def freeze_live_batch(
    db: Session,
    batch_id: int,
    *,
    round_number: int | None = None,
) -> Batch:
    """Freeze a batch as a live round. Explicitly refuses eval and dev batches."""
    batch = db.get(Batch, batch_id)
    if batch is None:
        raise LookupError(f"Batch #{batch_id} not found.")
    if batch.purpose != "live":
        raise ValueError(
            f"Refusing to freeze batch #{batch_id}: purpose is '{batch.purpose}', expected 'live'."
        )

    if round_number is not None:
        round_num = round_number
    elif batch.round_number is not None:
        round_num = batch.round_number
    else:
        max_round = db.scalar(select(func.max(Batch.round_number)))
        round_num = (max_round or 0) + 1

    batch.round_number = round_num
    batch.is_frozen = True
    db.commit()
    db.refresh(batch)
    return batch


@router.get("")
def get_dashboard(
    include_demo: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    return compute_dashboard_stats(db, include_demo=include_demo)


@router.post("/rounds/freeze")
def freeze_live_round(
    payload: FreezeRoundRequest,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    try:
        batch = freeze_live_batch(db, payload.batch_id, round_number=payload.round_number)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "batch_id": batch.id,
        "round_number": batch.round_number,
        "is_frozen": batch.is_frozen,
    }
