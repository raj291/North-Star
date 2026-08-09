# Local Event Lifecycle and Backend

Steps 7 and 8 complete the local computer-vision milestone. They turn temporal observations
into reviewable records without treating a model output as a final safety judgment.

## Event lifecycle

Each camera-session and anonymous-track pair can have at most one open missing-hardhat event:

```text
candidate -> active -> resolved
```

- A visible head with no associated hardhat creates a candidate.
- The event becomes active only after the temporal 80%-over-three-seconds rule passes.
- A one-frame miss never becomes active.
- Sustained helmet detection, track loss, or session shutdown resolves the event.
- While open, repeated frames update the same event rather than creating duplicates.
- Unknown or occluded observations do not create negative evidence.

Evidence selection scores person confidence, visible size, absence ratio, and sharpness. A
better frame replaces an earlier one. Each event can retain the original JPEG, annotated
JPEG, and JSON metadata.

## Generate local events

```bash
.venv/bin/construction-safety inference webcam \
  --device mps \
  --persist-events \
  --camera-session macbook_demo
```

Default outputs:

```text
outputs/events/events.db
outputs/events/evidence/<event_id>/evidence_original.jpg
outputs/events/evidence/<event_id>/evidence_annotated.jpg
outputs/events/evidence/<event_id>/evidence_metadata.json
```

## Run the review API

Install backend dependencies and start the server:

```bash
.venv/bin/pip install -e '.[backend]'
.venv/bin/construction-safety backend serve
```

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

| Interface | Purpose |
|---|---|
| `GET /health` | Readiness check |
| `GET /events` | Query events by state or camera session |
| `GET /events/{event_id}` | Retrieve one event |
| `POST /events/{event_id}/review` | Record a human decision and notes |
| `GET /stream/events` | Replay durable transitions after a sequence number |
| `WS /ws/events` | Receive durable transitions over WebSocket |

The SQLite stream is ordered and replayable, so a disconnected client can resume using its
last sequence number. It is suitable for a local single-node milestone. PostgreSQL, Redis,
authentication, retention enforcement, and a reviewer dashboard remain production deployment
work and must be designed for the target site rather than simulated locally.

## Docker

```bash
docker build -t north-star-api .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/outputs/events:/app/outputs/events" \
  north-star-api
```

The API stores only anonymous track references and selected evidence. It performs no facial
recognition and must remain a human-review decision-support system.
