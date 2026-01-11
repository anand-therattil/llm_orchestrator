"""
LLM State Manager - Built on the flexible FSM core.

This shows how to build an LLM orchestrator using the flexible FSM.
You can customize states, add new ones, and define complex flows.
"""

import asyncio
import logging
from enum import Enum, auto
from typing import Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

from fsm_core import FlexibleFSM, FSMBuilder, FSMContext, TransitionGuard

logger = logging.getLogger(__name__)


# =============================================================================
# LLM-Specific Context (extends FSMContext)
# =============================================================================

@dataclass
class Message:
    """A conversation message."""
    role: str
    content: str
    name: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class LLMContext(FSMContext):
    """
    Extended context for LLM workflows.
    Inherits from FSMContext so it works with FlexibleFSM.
    """
    conversation_history: list[Message] = field(default_factory=list)
    current_input: Optional[str] = None
    last_response: Optional[str] = None
    last_error: Optional[str] = None
    retry_count: int = 0
    max_retries: int = 3
    tool_calls: list[dict] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, role: str, content: str) -> None:
        self.conversation_history.append(Message(role=role, content=content))
    
    def get_messages(self) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in self.conversation_history]


# =============================================================================
# Example: Default LLM States
# =============================================================================

class DefaultLLMStates(Enum):
    """Default states for a typical LLM workflow."""
    IDLE = auto()
    RECEIVING_INPUT = auto()
    PREPARING = auto()
    CALLING_LLM = auto()
    PROCESSING_RESPONSE = auto()
    EXECUTING_TOOLS = auto()
    VALIDATING = auto()
    ERROR = auto()
    COMPLETE = auto()


# =============================================================================
# Guard Functions (Transition Conditions)
# =============================================================================

def has_tool_calls(ctx: FSMContext) -> bool:
    """Check if LLM requested tool calls."""
    if isinstance(ctx, LLMContext):
        return len(ctx.tool_calls) > 0
    return False


def no_tool_calls(ctx: FSMContext) -> bool:
    """Check if no tool calls."""
    return not has_tool_calls(ctx)


def has_error(ctx: FSMContext) -> bool:
    """Check if there's an error."""
    if isinstance(ctx, LLMContext):
        return ctx.last_error is not None
    return ctx.get("error") is not None


def no_error(ctx: FSMContext) -> bool:
    """Check if no error."""
    return not has_error(ctx)


def can_retry(ctx: FSMContext) -> bool:
    """Check if retry is possible."""
    if isinstance(ctx, LLMContext):
        return ctx.retry_count < ctx.max_retries
    max_retries = ctx.get("max_retries", 3)
    retry_count = ctx.get("retry_count", 0)
    return retry_count < max_retries


def cannot_retry(ctx: FSMContext) -> bool:
    """Check if max retries exceeded."""
    return not can_retry(ctx)


def response_valid(ctx: FSMContext) -> bool:
    """Check if response passes validation."""
    if isinstance(ctx, LLMContext):
        return ctx.last_response is not None and len(ctx.last_response.strip()) > 0
    return ctx.get("response_valid", False)


def response_invalid(ctx: FSMContext) -> bool:
    """Check if response fails validation."""
    return not response_valid(ctx)


def more_tools_pending(ctx: FSMContext) -> bool:
    """Check if more tool calls to process."""
    if isinstance(ctx, LLMContext):
        return len(ctx.tool_calls) > 0
    return False


def all_tools_done(ctx: FSMContext) -> bool:
    """Check if all tools processed."""
    return not more_tools_pending(ctx)


# =============================================================================
# LLM Handler (simplified for this example)
# =============================================================================

class SimpleLLMHandler:
    """
    Simplified LLM handler for demonstration.
    Replace with the full llm_handler.py for real usage.
    """
    
    def __init__(self, model_name: str = "mock"):
        self.model_name = model_name
        self._initialized = False
    
    async def initialize(self) -> None:
        logger.info(f"Initializing LLM: {self.model_name}")
        await asyncio.sleep(0.1)  # Simulate loading
        self._initialized = True
    
    async def generate(self, messages: list[dict], **kwargs) -> dict:
        """Generate a response."""
        if not self._initialized:
            await self.initialize()
        
        # Mock response - replace with real LLM call
        await asyncio.sleep(0.2)
        
        last_user_msg = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break
        
        return {
            "content": f"Mock response to: {last_user_msg[:50]}...",
            "tool_calls": [],
            "finish_reason": "stop",
        }
    
    async def cleanup(self) -> None:
        logger.info("LLM handler cleaned up")


# =============================================================================
# Pre-built LLM FSM Factory
# =============================================================================

def create_default_llm_fsm(
    llm_handler: Optional[SimpleLLMHandler] = None,
    system_prompt: str = "You are a helpful assistant.",
) -> tuple[FlexibleFSM[DefaultLLMStates], LLMContext]:
    """
    Create a default LLM FSM with standard states and transitions.
    
    Returns:
        Tuple of (FSM, Context)
    """
    
    handler = llm_handler or SimpleLLMHandler()
    context = LLMContext()
    context.set("system_prompt", system_prompt)
    context.set("llm_handler", handler)
    
    S = DefaultLLMStates  # Shorthand
    
    # Define state handlers
    async def on_receiving_input(ctx: LLMContext):
        logger.info("Receiving input...")
        # Input should already be set in ctx.current_input
        if ctx.current_input:
            ctx.add_message("user", ctx.current_input)
    
    async def on_preparing(ctx: LLMContext):
        logger.info("Preparing request...")
        ctx.last_error = None  # Clear previous errors
    
    async def on_calling_llm(ctx: LLMContext):
        logger.info("Calling LLM...")
        try:
            handler = ctx.get("llm_handler")
            messages = ctx.get_messages()
            
            # Add system prompt
            system = ctx.get("system_prompt", "You are a helpful assistant.")
            full_messages = [{"role": "system", "content": system}] + messages
            
            response = await handler.generate(full_messages)
            
            ctx.last_response = response.get("content", "")
            ctx.tool_calls = response.get("tool_calls", [])
            
        except Exception as e:
            logger.error(f"LLM error: {e}")
            ctx.last_error = str(e)
    
    async def on_processing_response(ctx: LLMContext):
        logger.info("Processing response...")
        # Add assistant response to history
        if ctx.last_response:
            ctx.add_message("assistant", ctx.last_response)
    
    async def on_executing_tools(ctx: LLMContext):
        logger.info("Executing tools...")
        if ctx.tool_calls:
            tool_call = ctx.tool_calls.pop(0)
            # Execute tool (implement your tool logic)
            result = f"Tool result for {tool_call.get('name', 'unknown')}"
            ctx.tool_results[tool_call.get("id", "0")] = result
            ctx.add_message("tool", result)
    
    async def on_validating(ctx: LLMContext):
        logger.info("Validating response...")
        # Add custom validation logic here
        pass
    
    async def on_error(ctx: LLMContext):
        logger.error(f"Error state: {ctx.last_error}")
        ctx.retry_count += 1
    
    async def on_complete(ctx: LLMContext):
        logger.info("Complete!")
    
    # Build the FSM
    fsm = (FSMBuilder(S.IDLE)
        # IDLE - waiting for input
        .state(S.IDLE)
            .transition_to(S.RECEIVING_INPUT)
        
        # RECEIVING_INPUT - got user message
        .state(S.RECEIVING_INPUT)
            .handler(on_receiving_input)
            .transition_to(S.PREPARING)
        
        # PREPARING - build the request
        .state(S.PREPARING)
            .handler(on_preparing)
            .transition_to(S.CALLING_LLM)
        
        # CALLING_LLM - make the API call
        .state(S.CALLING_LLM)
            .handler(on_calling_llm)
            .transition_to(S.ERROR, guard=has_error, priority=10)
            .transition_to(S.PROCESSING_RESPONSE, guard=no_error)
        
        # PROCESSING_RESPONSE - parse the response  
        .state(S.PROCESSING_RESPONSE)
            .handler(on_processing_response)
            .transition_to(S.EXECUTING_TOOLS, guard=has_tool_calls, priority=10)
            .transition_to(S.VALIDATING, guard=no_tool_calls)
        
        # EXECUTING_TOOLS - run requested tools
        .state(S.EXECUTING_TOOLS)
            .handler(on_executing_tools)
            .transition_to(S.EXECUTING_TOOLS, guard=more_tools_pending, priority=10)
            .transition_to(S.PREPARING, guard=all_tools_done)  # Loop back to LLM
        
        # VALIDATING - check response quality
        .state(S.VALIDATING)
            .handler(on_validating)
            .transition_to(S.ERROR, guard=response_invalid, priority=10)
            .transition_to(S.COMPLETE, guard=response_valid)
        
        # ERROR - handle failures
        .state(S.ERROR)
            .handler(on_error)
            .transition_to(S.PREPARING, guard=can_retry, priority=10)
            .transition_to(S.COMPLETE, guard=cannot_retry)  # Give up
        
        # COMPLETE - terminal state
        .state(S.COMPLETE)
            .handler(on_complete)
            .terminal()
        
        .on_any_transition(lambda ctx, old, new: 
            logger.debug(f"Transition: {old.name} -> {new.name}"))
        
        .build()
    )
    
    fsm.context = context
    return fsm, context


# =============================================================================
# Custom FSM Example: Approval Workflow
# =============================================================================

class ApprovalStates(Enum):
    """States for a content approval workflow."""
    DRAFT = auto()
    GENERATING = auto()
    HUMAN_REVIEW = auto()
    REVISION_NEEDED = auto()
    APPROVED = auto()
    REJECTED = auto()
    PUBLISHED = auto()


def create_approval_workflow_fsm() -> FlexibleFSM[ApprovalStates]:
    """
    Example: A more complex workflow with human-in-the-loop.
    
    Flow:
        DRAFT -> GENERATING -> HUMAN_REVIEW
                                    |
                    +---------------+---------------+
                    |               |               |
                    v               v               v
               REVISION_NEEDED  APPROVED        REJECTED
                    |               |
                    v               v
               GENERATING      PUBLISHED
    """
    S = ApprovalStates
    
    async def generate_content(ctx: FSMContext):
        logger.info("Generating content with LLM...")
        # Your LLM generation logic
        ctx.set("content", "Generated content here...")
        ctx.set("generation_count", ctx.get("generation_count", 0) + 1)
    
    async def wait_for_review(ctx: FSMContext):
        logger.info("Waiting for human review...")
        # In practice, this would wait for user input
        # For demo, we auto-approve after first generation
        if ctx.get("generation_count", 0) > 1:
            ctx.set("review_decision", "approved")
        else:
            ctx.set("review_decision", "revision")
            ctx.set("feedback", "Please make it more concise")
    
    async def apply_revision(ctx: FSMContext):
        logger.info(f"Applying revision based on: {ctx.get('feedback')}")
        # Modify the prompt based on feedback
    
    async def publish(ctx: FSMContext):
        logger.info("Publishing content!")
        ctx.set("published", True)
    
    # Guards
    def is_approved(ctx: FSMContext) -> bool:
        return ctx.get("review_decision") == "approved"
    
    def is_rejected(ctx: FSMContext) -> bool:
        return ctx.get("review_decision") == "rejected"
    
    def needs_revision(ctx: FSMContext) -> bool:
        return ctx.get("review_decision") == "revision"
    
    fsm = (FSMBuilder(S.DRAFT)
        .state(S.DRAFT)
            .transition_to(S.GENERATING)
        
        .state(S.GENERATING)
            .handler(generate_content)
            .transition_to(S.HUMAN_REVIEW)
        
        .state(S.HUMAN_REVIEW)
            .handler(wait_for_review)
            .transition_to(S.APPROVED, guard=is_approved, priority=10)
            .transition_to(S.REJECTED, guard=is_rejected, priority=5)
            .transition_to(S.REVISION_NEEDED, guard=needs_revision)
        
        .state(S.REVISION_NEEDED)
            .handler(apply_revision)
            .transition_to(S.GENERATING)
        
        .state(S.APPROVED)
            .transition_to(S.PUBLISHED)
        
        .state(S.PUBLISHED)
            .handler(publish)
            .terminal()
        
        .state(S.REJECTED)
            .terminal()
        
        .build()
    )
    
    return fsm


# =============================================================================
# Usage Examples
# =============================================================================

async def example_default_workflow():
    """Run the default LLM workflow."""
    print("\n" + "=" * 50)
    print("Default LLM Workflow")
    print("=" * 50)
    
    fsm, context = create_default_llm_fsm()
    
    # Set the user input
    context.current_input = "Hello, what is the capital of France?"
    
    # Start from RECEIVING_INPUT (skip IDLE)
    fsm.current_state = DefaultLLMStates.RECEIVING_INPUT
    
    # Run the FSM
    final_context = await fsm.run(context)
    
    print(f"\nFinal response: {final_context.last_response}")
    print(f"Conversation: {len(final_context.conversation_history)} messages")


async def example_approval_workflow():
    """Run the approval workflow."""
    print("\n" + "=" * 50)
    print("Approval Workflow")
    print("=" * 50)
    
    fsm = create_approval_workflow_fsm()
    
    # Visualize the FSM
    print(fsm.visualize())
    
    # Run it
    context = FSMContext()
    final_context = await fsm.run(context)
    
    print(f"\nPublished: {final_context.get('published')}")
    print(f"Generations: {final_context.get('generation_count')}")


async def example_custom_states():
    """Create a completely custom workflow."""
    print("\n" + "=" * 50)
    print("Custom States Example")
    print("=" * 50)
    
    # Define your own states
    class MyStates(Enum):
        START = auto()
        FETCH_DATA = auto()
        ANALYZE = auto()
        SUMMARIZE = auto()
        FORMAT_OUTPUT = auto()
        DONE = auto()
    
    # Define handlers
    async def fetch(ctx):
        print("  Fetching data...")
        ctx.set("data", [1, 2, 3, 4, 5])
    
    async def analyze(ctx):
        print("  Analyzing...")
        data = ctx.get("data", [])
        ctx.set("analysis", {"sum": sum(data), "count": len(data)})
    
    async def summarize(ctx):
        print("  Summarizing...")
        analysis = ctx.get("analysis", {})
        ctx.set("summary", f"Sum={analysis.get('sum')}, Count={analysis.get('count')}")
    
    async def format_output(ctx):
        print("  Formatting...")
        ctx.set("output", f"Report: {ctx.get('summary')}")
    
    # Build it
    S = MyStates
    fsm = (FSMBuilder(S.START)
        .state(S.START).transition_to(S.FETCH_DATA)
        .state(S.FETCH_DATA).handler(fetch).transition_to(S.ANALYZE)
        .state(S.ANALYZE).handler(analyze).transition_to(S.SUMMARIZE)
        .state(S.SUMMARIZE).handler(summarize).transition_to(S.FORMAT_OUTPUT)
        .state(S.FORMAT_OUTPUT).handler(format_output).transition_to(S.DONE)
        .state(S.DONE).terminal()
        .build()
    )
    
    print(fsm.visualize())
    
    context = FSMContext()
    await fsm.run(context)
    
    print(f"\nOutput: {context.get('output')}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    asyncio.run(example_default_workflow())
    asyncio.run(example_approval_workflow())
    asyncio.run(example_custom_states())
