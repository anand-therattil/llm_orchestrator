"""
Shared data structures for the LLM State Manager system.
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime


class State(Enum):
    """All possible states in the FSM."""
    IDLE = auto()
    RECEIVING_INPUT = auto()
    PREPARING_REQUEST = auto()
    AWAITING_LLM = auto()
    PROCESSING_RESPONSE = auto()
    EXECUTING_TOOL = auto()
    VALIDATING = auto()
    ERROR = auto()
    COMPLETE = auto()


class FinishReason(Enum):
    """Why the LLM stopped generating."""
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALL = "tool_call"
    ERROR = "error"


@dataclass
class Message:
    """A single message in the conversation."""
    role: str  # "system", "user", "assistant", "tool"
    content: str
    name: Optional[str] = None  # For tool messages
    tool_call_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ToolCall:
    """A tool call requested by the LLM."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMRequest:
    """Request structure sent to the LLM handler."""
    messages: list[Message]
    system_prompt: Optional[str] = None
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    tools: Optional[list[dict]] = None
    stop_sequences: Optional[list[str]] = None


@dataclass
class LLMResponse:
    """Response structure returned from the LLM handler."""
    content: str
    finish_reason: FinishReason
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    generation_time: float = 0.0
    raw_response: Optional[dict] = None


@dataclass
class LLMError:
    """Error structure for LLM failures."""
    error_type: str
    message: str
    retryable: bool
    original_error: Optional[Exception] = None


@dataclass
class StateContext:
    """All context data carried through states."""
    conversation_history: list[Message] = field(default_factory=list)
    current_state: State = State.IDLE
    previous_state: Optional[State] = None
    retry_count: int = 0
    max_retries: int = 3
    last_error: Optional[LLMError] = None
    last_response: Optional[LLMResponse] = None
    pending_tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    def update_state(self, new_state: State) -> None:
        """Transition to a new state."""
        self.previous_state = self.current_state
        self.current_state = new_state
        self.updated_at = datetime.now()

    def add_message(self, message: Message) -> None:
        """Add a message to conversation history."""
        self.conversation_history.append(message)
        self.updated_at = datetime.now()

    def clear_error(self) -> None:
        """Clear error state."""
        self.last_error = None
        self.retry_count = 0
