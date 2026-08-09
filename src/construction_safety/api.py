from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from construction_safety.events import EventState, SQLiteEventStore


class EventReview(BaseModel):
    decision: Literal["confirmed", "false_positive", "dismissed"]
    reviewer: str = Field(min_length=1, max_length=100)
    notes: str = Field(default="", max_length=2000)


def create_app(database_path: Path) -> FastAPI:
    store = SQLiteEventStore(database_path)
    app = FastAPI(
        title="North Star Construction Safety API",
        version="0.1.0",
        description="Local review API for probable PPE safety events.",
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "database": str(database_path.resolve())}

    @app.get("/events")
    def events(
        state: EventState | None = None,
        camera_session: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, object]:
        records = store.list_events(
            state=state.value if state else None,
            camera_session=camera_session,
            limit=limit,
        )
        return {"events": records, "count": len(records)}

    @app.get("/stream/events")
    def event_stream(
        after_sequence: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, object]:
        records = store.stream(after_sequence=after_sequence, limit=limit)
        next_sequence = records[-1]["sequence"] if records else after_sequence
        return {"events": records, "next_sequence": next_sequence}

    @app.get("/events/{event_id}")
    def event(event_id: str) -> dict[str, object]:
        record = store.get_event(event_id)
        if record is None:
            raise HTTPException(status_code=404, detail="event not found")
        return record

    @app.post("/events/{event_id}/review")
    def review(event_id: str, request: EventReview) -> dict[str, object]:
        record = store.review(
            event_id,
            decision=request.decision,
            reviewer=request.reviewer,
            notes=request.notes,
        )
        if record is None:
            raise HTTPException(status_code=404, detail="event not found")
        return record

    @app.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket, after_sequence: int = 0) -> None:
        await websocket.accept()
        cursor = max(0, after_sequence)
        try:
            while True:
                records = store.stream(after_sequence=cursor, limit=100)
                for record in records:
                    await websocket.send_json(record)
                    cursor = int(record["sequence"])
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.25)
                    if message["type"] == "websocket.disconnect":
                        return
                except TimeoutError:
                    continue
        except (WebSocketDisconnect, RuntimeError):
            return

    return app
