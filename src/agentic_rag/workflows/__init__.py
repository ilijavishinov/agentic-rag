"""Four ways to answer a question, all behind the same interface."""

from agentic_rag.workflows.agent import AgentWorkflow
from agentic_rag.workflows.base import EvidenceWorkflow, Workflow
from agentic_rag.workflows.multi_hop import MultiHopWorkflow
from agentic_rag.workflows.standard import StandardWorkflow
from agentic_rag.workflows.two_pass import TwoPassWorkflow

__all__ = [
    "AgentWorkflow",
    "EvidenceWorkflow",
    "MultiHopWorkflow",
    "StandardWorkflow",
    "TwoPassWorkflow",
    "Workflow",
]
