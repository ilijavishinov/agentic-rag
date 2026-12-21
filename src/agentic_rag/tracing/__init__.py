"""What happened on the way to an answer: recorded, shown live, kept and reviewed."""

from agentic_rag.tracing.model_calls import ModelCallTracer, note_real_request
from agentic_rag.tracing.recorder import Recorder, Stage, note, recording, stage, table
from agentic_rag.tracing.review import Gap, find_gaps, locate_loss
from agentic_rag.tracing.store import STOPPED, Trace, TraceStore, new_trace_id
from agentic_rag.tracing.techniques import Technique

__all__ = [
    "STOPPED",
    "Gap",
    "ModelCallTracer",
    "Recorder",
    "Stage",
    "Technique",
    "Trace",
    "TraceStore",
    "find_gaps",
    "locate_loss",
    "new_trace_id",
    "note",
    "note_real_request",
    "recording",
    "stage",
    "table",
]
