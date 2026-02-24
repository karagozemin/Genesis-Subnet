"""
TAU Subnet — Task Server API
==============================

A FastAPI server that exposes the TAU subnet's task generation
and scoring pipeline over HTTP.  This allows external miners
to fetch tasks, submit responses, and receive scores.

Endpoints
---------
    GET  /health            — Liveness check
    GET  /epoch/{epoch}     — Get all tasks for an epoch
    POST /submit            — Submit miner responses
    GET  /scores/{epoch}    — Retrieve epoch score breakdown
    GET  /state             — Current validator state
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tau.config import DEFAULT_CONFIG
from tau.task_generator import TaskGenerator


# ── Pydantic models ────────────────────────────────────────────────


class TaskOut(BaseModel):
    task_id: str
    epoch: int
    category: int
    difficulty: float
    context_length: int
    prompt: str


class MinerSubmission(BaseModel):
    miner_uid: int
    task_id: str
    prediction: List[float]
    confidence: float = Field(ge=0.0, le=1.0)


class ScoreOut(BaseModel):
    miner_uid: int
    accuracy: float
    robustness: float
    consistency: float
    overconfidence_penalty: float
    composite: float


class HealthOut(BaseModel):
    status: str = "ok"
    subnet: str = "TAU"
    version: str = "0.1.0"


# ── Application ────────────────────────────────────────────────────

app = FastAPI(
    title="TAU Subnet — Task Server",
    description="Proof-of-Generalization task distribution and scoring API",
    version="0.1.0",
)

task_gen = TaskGenerator(DEFAULT_CONFIG)

# In-memory stores (production would use the SQLite backend)
_task_cache: Dict[int, List[TaskOut]] = {}
_submissions: Dict[int, Dict[int, List[MinerSubmission]]] = {}  # epoch → uid → subs
_scores: Dict[int, Dict[int, ScoreOut]] = {}


@app.get("/health", response_model=HealthOut)
async def health():
    """Liveness probe."""
    return HealthOut()


@app.get("/epoch/{epoch}", response_model=List[TaskOut])
async def get_epoch_tasks(epoch: int):
    """Retrieve all tasks for a given epoch (generated on first access)."""
    if epoch < 0:
        raise HTTPException(status_code=400, detail="Epoch must be ≥ 0")

    if epoch not in _task_cache:
        tasks = task_gen.generate_epoch_tasks(epoch)
        _task_cache[epoch] = [
            TaskOut(
                task_id=t.task_id,
                epoch=t.epoch,
                category=t.category,
                difficulty=t.difficulty,
                context_length=t.context_length,
                prompt=t.prompt,
            )
            for t in tasks
        ]
    return _task_cache[epoch]


@app.post("/submit", status_code=201)
async def submit_response(submission: MinerSubmission):
    """Accept a miner's response to a single task.

    In production, the validator would batch-process these at epoch end.
    """
    # Find which epoch this task belongs to
    target_epoch: Optional[int] = None
    for epoch, tasks in _task_cache.items():
        if any(t.task_id == submission.task_id for t in tasks):
            target_epoch = epoch
            break

    if target_epoch is None:
        raise HTTPException(
            status_code=404,
            detail=f"Task {submission.task_id} not found in any cached epoch",
        )

    _submissions.setdefault(target_epoch, {}).setdefault(
        submission.miner_uid, []
    ).append(submission)

    return {"status": "accepted", "epoch": target_epoch}


@app.get("/scores/{epoch}", response_model=Dict[int, ScoreOut])
async def get_scores(epoch: int):
    """Return score breakdowns for a completed epoch.

    Note: In this mock server, scores are only populated after
    the full simulation runs via ``main.py`` or the simulation script.
    """
    if epoch in _scores:
        return _scores[epoch]
    raise HTTPException(status_code=404, detail=f"No scores for epoch {epoch}")


@app.get("/state")
async def get_state():
    """Return summary of cached epochs and submissions."""
    return {
        "cached_epochs": sorted(_task_cache.keys()),
        "submissions": {
            epoch: {uid: len(subs) for uid, subs in uid_map.items()}
            for epoch, uid_map in _submissions.items()
        },
        "scored_epochs": sorted(_scores.keys()),
    }
