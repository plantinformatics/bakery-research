import logging
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Optional, Tuple

from ag_ui.core import (
    CustomEvent,
    ReasoningEndEvent,
    ReasoningMessageContentEvent,
    ReasoningMessageEndEvent,
    ReasoningMessageStartEvent,
    ReasoningStartEvent,
    RunAgentInput,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateSnapshotEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
)
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from Query import (
    ANSWER_THINKING_LEVEL,
    AVAILABLE_MODELS,
    AVAILABLE_REASONING_LEVELS,
    GEMINI_MODEL,
    LITERATURE_CONTEXT_CHARS_STEP,
    MAX_CHARACTERS,
    MAX_LITERATURE_CONTEXT_CHARS,
    MIN_LITERATURE_CONTEXT_CHARS,
    PRETZEL_DOCS_URL,
    ErrorEvent,
    PlantBioRAG,
    ReasoningEvent,
    ResultEvent,
    StageChangeEvent,
    TextEvent,
    UiDataEvent,
)

logger = logging.getLogger(__name__)

app = FastAPI()

# Allow the local Next.js UI (`frontend/`, typically :3000) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared across requests: holds the Neo4j/Gemini clients only, no per-run state.
rag = PlantBioRAG()


def _git_version() -> dict:
    """Commit/branch of the repo (frontend and backend share it) when this
    process started; uvicorn --reload restarts it, so it stays current in dev.
    Read-only git calls: if git is missing, there is no `.git`, or git refuses
    the repo (e.g. "dubious ownership" when it is owned by another user), the
    fields are None rather than an error. Set `APP_COMMIT` / `APP_BRANCH` to
    override, e.g. in a deployed image without `.git`."""
    repo_dir = Path(__file__).resolve().parent

    def git(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True, text=True,
                timeout=5, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    commit = os.getenv("APP_COMMIT") or git("rev-parse", "--short", "HEAD")
    branch = os.getenv("APP_BRANCH") or git("rev-parse", "--abbrev-ref", "HEAD")
    return {"commit": commit or None, "branch": branch or None}


BACKEND_VERSION = _git_version()
logger.info("Backend version: %s", BACKEND_VERSION)


def _forwarded_model_selection(
    input: RunAgentInput,
) -> Tuple[Optional[str], Optional[str]]:
    """Reads the frontend's model/reasoning selection out of `forwardedProps`.

    `frontend/hooks/use-model-config.ts` publishes the selection as
    `ModelContext.config.{modelName,reasoningEffort}`, which
    `AgUiThreadRuntimeCore.buildRunInput` (in `@assistant-ui/react-ag-ui`)
    spreads into `RunAgentInput.forwardedProps` on every run. `PlantBioRAG.
    query()` re-validates whatever comes back here against
    `AVAILABLE_MODELS`/`AVAILABLE_REASONING_LEVELS`: no selection at all
    (older frontend build) falls back to its defaults, but a stale or
    invalid explicit selection raises `UnavailableModelSelectionError`,
    which the `except Exception` below turns into a `RunErrorEvent`
    instead of silently answering with a different model than requested.
    """
    forwarded: Any = input.forwarded_props
    if not isinstance(forwarded, dict):
        return None, None
    model_name = forwarded.get("modelName")
    reasoning_level = forwarded.get("reasoningEffort")
    return (
        model_name if isinstance(model_name, str) else None,
        reasoning_level if isinstance(reasoning_level, str) else None,
    )


def _forwarded_max_context_chars(input: RunAgentInput) -> Optional[int]:
    """Reads the frontend's literature context budget out of
    `forwardedProps`, published by `frontend/components/literature-context-
    selector.tsx` as `ModelContext.config.maxLiteratureContextChars`.
    Missing -> `None` (backend default). Anything else is passed through
    as-is so `PlantBioRAG.query()` can reject invalid values rather than
    silently substituting the default."""
    forwarded: Any = input.forwarded_props
    if not isinstance(forwarded, dict):
        return None
    return forwarded.get("maxLiteratureContextChars")


def _latest_user_message(input: RunAgentInput) -> str:
    """Single-turn only: drive the pipeline off the latest user message,
    per the plan's scope boundary. Ignores prior conversation history."""
    for message in reversed(input.messages):
        if message.role != "user":
            continue
        content = message.content
        if isinstance(content, str):
            return content
        return "".join(
            part.text for part in content if getattr(part, "type", None) == "text"
        )
    return ""


async def _run_agui_events(input: RunAgentInput) -> AsyncGenerator[str, None]:
    """Drives `PlantBioRAG.query()` and maps its internal events onto
    `ag_ui.core` events, encoded as SSE strings."""
    encoder = EventEncoder()
    yield encoder.encode(
        RunStartedEvent(thread_id=input.thread_id, run_id=input.run_id)
    )

    message_id: Optional[str] = None
    reasoning_message_id: Optional[str] = None

    def _close_reasoning():
        nonlocal reasoning_message_id
        if reasoning_message_id is None:
            return []
        events = [
            encoder.encode(ReasoningMessageEndEvent(message_id=reasoning_message_id)),
            encoder.encode(ReasoningEndEvent(message_id=reasoning_message_id)),
        ]
        reasoning_message_id = None
        return events

    model_name, reasoning_level = _forwarded_model_selection(input)
    max_context_chars = _forwarded_max_context_chars(input)
    try:
        async for event in rag.query(
            _latest_user_message(input),
            max_context_chars=max_context_chars,
            model_name=model_name,
            reasoning_level=reasoning_level,
        ):
            if isinstance(event, StageChangeEvent):
                yield encoder.encode(
                    StateSnapshotEvent(snapshot=event.state.model_dump(mode="json"))
                )
            elif isinstance(event, ReasoningEvent):
                if reasoning_message_id is None:
                    reasoning_message_id = str(uuid.uuid4())
                    yield encoder.encode(
                        ReasoningStartEvent(message_id=reasoning_message_id)
                    )
                    yield encoder.encode(
                        ReasoningMessageStartEvent(
                            message_id=reasoning_message_id, role="reasoning"
                        )
                    )
                yield encoder.encode(
                    ReasoningMessageContentEvent(
                        message_id=reasoning_message_id, delta=event.text
                    )
                )
            elif isinstance(event, TextEvent):
                for e in _close_reasoning():
                    yield e
                if message_id is None:
                    message_id = str(uuid.uuid4())
                    yield encoder.encode(
                        TextMessageStartEvent(message_id=message_id, role="assistant")
                    )
                yield encoder.encode(
                    TextMessageContentEvent(message_id=message_id, delta=event.text)
                )
            elif isinstance(event, UiDataEvent):
                # Becomes a named `data` part of the current assistant message
                # in assistant-ui (see `frontend/components/message-data-boxes.tsx`).
                yield encoder.encode(CustomEvent(name=event.name, value=event.value))
            elif isinstance(event, ResultEvent):
                for e in _close_reasoning():
                    yield e
                if message_id is not None:
                    yield encoder.encode(TextMessageEndEvent(message_id=message_id))
                yield encoder.encode(
                    StateSnapshotEvent(snapshot=event.state.model_dump(mode="json"))
                )
                yield encoder.encode(
                    RunFinishedEvent(thread_id=input.thread_id, run_id=input.run_id)
                )
            elif isinstance(event, ErrorEvent):
                for e in _close_reasoning():
                    yield e
                if message_id is not None:
                    yield encoder.encode(TextMessageEndEvent(message_id=message_id))
                yield encoder.encode(
                    RunErrorEvent(message=event.state.error or "Unknown error")
                )
    except Exception as e:
        logger.exception("Unhandled error while streaming AG-UI events: %s", e)
        for ev in _close_reasoning():
            yield ev
        if message_id is not None:
            yield encoder.encode(TextMessageEndEvent(message_id=message_id))
        yield encoder.encode(RunErrorEvent(message=str(e)))


@app.post("/agent")
async def run_agent(input: RunAgentInput) -> StreamingResponse:
    encoder = EventEncoder()
    return StreamingResponse(
        _run_agui_events(input), media_type=encoder.get_content_type()
    )


# Also on GET /agent: in production the proxy maps its root to /agent, so the
# public agent URL has no "/agent" suffix for `frontend/lib/agent.ts` to swap
# for "/options", and the frontend requests its options from the agent URL.
@app.get("/agent")
@app.get("/options")
async def get_options() -> dict:
    """Model/reasoning choices for the frontend's selectors
    (`frontend/components/model-selector.tsx`), kept in sync with what
    `PlantBioRAG.query()` actually accepts (`frontend/config/models.json`,
    loaded by `Query.py`)."""
    return {
        "models": AVAILABLE_MODELS,
        "defaultModel": GEMINI_MODEL,
        "reasoningLevels": AVAILABLE_REASONING_LEVELS,
        "defaultReasoningLevel": ANSWER_THINKING_LEVEL,
        # Literature context slider
        # (`frontend/components/literature-context-selector.tsx`).
        "minLiteratureContextChars": MIN_LITERATURE_CONTEXT_CHARS,
        "maxLiteratureContextChars": MAX_LITERATURE_CONTEXT_CHARS,
        "literatureContextCharsStep": LITERATURE_CONTEXT_CHARS_STEP,
        "defaultLiteratureContextChars": MAX_CHARACTERS,
        # Link for the composer's Pretzel indicator
        # (`frontend/components/pretzel-pathway-indicator.tsx`).
        "pretzelDocsUrl": PRETZEL_DOCS_URL,
        # Shown under the composer (`frontend/components/app-version.tsx`)
        # and in chat exports.
        "backendVersion": BACKEND_VERSION,
    }
