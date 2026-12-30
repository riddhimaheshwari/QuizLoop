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
    batch = db.get(Batch, payload.batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch not found.")

    if payload.round_number is not None:
        round_num = payload.round_number
    else:
        max_round = db.scalar(select(func.max(Batch.round_number)))
        round_num = (max_round or 0) + 1

    batch.purpose = "live"
    batch.round_number = round_num
    batch.is_frozen = True
    db.commit()
    return {
        "batch_id": batch.id,
        "round_number": batch.round_number,
        "is_frozen": batch.is_frozen,
    }
