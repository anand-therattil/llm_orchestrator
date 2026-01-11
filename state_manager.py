"""
State Manager - FSM orchestrator for LLM workflows.

This module owns the state machine logic and coordinates
all components including the LLM handler and tools.
"""

import asyncio
import logging
from typing import Any, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime

from types1 import (
    State,
    StateContext,
    Message,
    LLMRequest,
    LLMResponse,
    LLMError,
    ToolCall,
    FinishReason,
)
from llm_handler import LLMHandler, LLMConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class StateManagerConfig:
    """Configuration for the state manager."""
    system_prompt: str = "You are a helpful AI assistant."
    max_retries: int = 3
    max_conversation_turns: int = 50
    max_tool_iterations: int = 10
    llm_config: Optional[LLMConfig] = None


# Type alias for tool functions
ToolFunction = Callable[[dict[str, Any]], Any]


class StateManager:
    """
    FSM-based orchestrator for LLM workflows.
    
    Responsibilities:
    - Maintain current state and context
    - Handle state transitions
    - Coordinate LLM calls via handler
    - Execute tools when requested
    - Manage conversation history
    - Handle errors and retries
    """

    def __init__(self, config: Optional[StateManagerConfig] = None):
        self.config = config or StateManagerConfig()
        self.context = StateContext()
        self.llm_handler = LLMHandler(self.config.llm_config)
        self.tools: dict[str, ToolFunction] = {}
        self.tool_definitions: list[dict] = []
        
        # State transition callbacks
        self._on_state_change: Optional[Callable[[State, State], None]] = None
        self._on_response: Optional[Callable[[str], None]] = None

    # =========================================================================
    # Public API
    # =========================================================================

    async def initialize(self) -> None:
        """Initialize the state manager and LLM handler."""
        logger.info("Initializing state manager...")
        await self.llm_handler.initialize()
        self._transition(State.IDLE)
        logger.info("State manager ready")

    async def process_input(self, user_input: str) -> str:
        """
        Main entry point: process user input and return response.
        
        This drives the FSM through its states until completion.
        """
        logger.info(f"Processing input: {user_input[:50]}...")
        
        # Add user message to history
        self._transition(State.RECEIVING_INPUT)
        self.context.add_message(Message(role="user", content=user_input))
        
        # Drive the state machine
        response = await self._run_state_machine()
        
        return response

    def register_tool(
        self,
        name: str,
        function: ToolFunction,
        description: str,
        parameters: dict[str, Any],
    ) -> None:
        """Register a tool that the LLM can call."""
        self.tools[name] = function
        self.tool_definitions.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            }
        })
        logger.info(f"Registered tool: {name}")

    def on_state_change(self, callback: Callable[[State, State], None]) -> None:
        """Register a callback for state changes."""
        self._on_state_change = callback

    def on_response(self, callback: Callable[[str], None]) -> None:
        """Register a callback for LLM responses."""
        self._on_response = callback

    def get_conversation_history(self) -> list[Message]:
        """Get the full conversation history."""
        return self.context.conversation_history.copy()

    def clear_history(self) -> None:
        """Clear conversation history and reset state."""
        self.context = StateContext()
        self._transition(State.IDLE)
        logger.info("Conversation history cleared")

    async def shutdown(self) -> None:
        """Clean up resources."""
        await self.llm_handler.cleanup()
        logger.info("State manager shut down")

    # =========================================================================
    # State Machine Logic
    # =========================================================================

    async def _run_state_machine(self) -> str:
        """
        Run the state machine until we reach COMPLETE or ERROR.
        
        Returns the final response to the user.
        """
        tool_iterations = 0
        
        while True:
            current_state = self.context.current_state
            logger.debug(f"Current state: {current_state}")
            
            # State handlers
            if current_state == State.RECEIVING_INPUT:
                self._transition(State.PREPARING_REQUEST)
                
            elif current_state == State.PREPARING_REQUEST:
                await self._handle_preparing_request()
                
            elif current_state == State.AWAITING_LLM:
                await self._handle_awaiting_llm()
                
            elif current_state == State.PROCESSING_RESPONSE:
                next_state = self._handle_processing_response()
                self._transition(next_state)
                
            elif current_state == State.EXECUTING_TOOL:
                tool_iterations += 1
                if tool_iterations > self.config.max_tool_iterations:
                    self._handle_error("Max tool iterations exceeded")
                else:
                    await self._handle_executing_tool()
                
            elif current_state == State.VALIDATING:
                next_state = self._handle_validation()
                self._transition(next_state)
                
            elif current_state == State.ERROR:
                return self._handle_error_state()
                
            elif current_state == State.COMPLETE:
                return self._get_final_response()
                
            elif current_state == State.IDLE:
                # Shouldn't get here during processing
                logger.warning("Unexpected IDLE state during processing")
                break
                
            # Prevent infinite loops
            await asyncio.sleep(0)

        return "An unexpected error occurred."

    def _transition(self, new_state: State) -> None:
        """Transition to a new state with logging and callbacks."""
        old_state = self.context.current_state
        self.context.update_state(new_state)
        
        logger.info(f"State transition: {old_state.name} -> {new_state.name}")
        
        if self._on_state_change:
            self._on_state_change(old_state, new_state)

    # =========================================================================
    # State Handlers
    # =========================================================================

    async def _handle_preparing_request(self) -> None:
        """Prepare the LLM request."""
        # Check conversation length
        if len(self.context.conversation_history) > self.config.max_conversation_turns * 2:
            logger.warning("Conversation too long, consider summarization")
        
        self._transition(State.AWAITING_LLM)

    async def _handle_awaiting_llm(self) -> None:
        """Send request to LLM and wait for response."""
        request = LLMRequest(
            messages=self.context.conversation_history,
            system_prompt=self.config.system_prompt,
            tools=self.tool_definitions if self.tools else None,
        )
        
        logger.info("Sending request to LLM...")
        result = await self.llm_handler.generate(request)
        
        if isinstance(result, LLMError):
            self._handle_error(result.message, result.retryable)
        else:
            self.context.last_response = result
            self.context.clear_error()
            self._transition(State.PROCESSING_RESPONSE)
            
            if self._on_response:
                self._on_response(result.content)

    def _handle_processing_response(self) -> State:
        """Process the LLM response and determine next state."""
        response = self.context.last_response
        
        if response is None:
            return State.ERROR
        
        # Check for tool calls
        if response.tool_calls:
            self.context.pending_tool_calls = response.tool_calls.copy()
            return State.EXECUTING_TOOL
        
        # Add assistant message to history
        self.context.add_message(Message(
            role="assistant",
            content=response.content
        ))
        
        return State.VALIDATING

    async def _handle_executing_tool(self) -> None:
        """Execute pending tool calls."""
        if not self.context.pending_tool_calls:
            self._transition(State.VALIDATING)
            return
        
        tool_call = self.context.pending_tool_calls.pop(0)
        logger.info(f"Executing tool: {tool_call.name}")
        
        try:
            if tool_call.name not in self.tools:
                raise ValueError(f"Unknown tool: {tool_call.name}")
            
            # Execute the tool
            tool_fn = self.tools[tool_call.name]
            result = await self._execute_tool(tool_fn, tool_call.arguments)
            
            # Store result
            self.context.tool_results[tool_call.id] = result
            
            # Add tool result to conversation
            self.context.add_message(Message(
                role="tool",
                content=str(result),
                name=tool_call.name,
                tool_call_id=tool_call.id,
            ))
            
            logger.info(f"Tool {tool_call.name} completed")
            
            # If more tool calls pending, continue; otherwise back to LLM
            if self.context.pending_tool_calls:
                # Stay in EXECUTING_TOOL state
                pass
            else:
                # Go back to LLM with tool results
                self._transition(State.PREPARING_REQUEST)
                
        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            self._handle_error(f"Tool error: {e}", retryable=False)

    async def _execute_tool(
        self, 
        tool_fn: ToolFunction, 
        arguments: dict[str, Any]
    ) -> Any:
        """Execute a tool function, handling sync and async."""
        if asyncio.iscoroutinefunction(tool_fn):
            return await tool_fn(arguments)
        else:
            # Run sync function in executor
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, tool_fn, arguments)

    def _handle_validation(self) -> State:
        """Validate the response before completing."""
        response = self.context.last_response
        
        if response is None:
            return State.ERROR
        
        # Basic validation checks
        if not response.content or response.content.strip() == "":
            logger.warning("Empty response from LLM")
            # Could retry or return error
            return State.COMPLETE  # Accept empty for now
        
        # Check for potential issues
        if response.finish_reason == FinishReason.LENGTH:
            logger.warning("Response was truncated due to length")
        
        return State.COMPLETE

    def _handle_error(self, message: str, retryable: bool = True) -> None:
        """Handle an error, potentially retrying."""
        self.context.last_error = LLMError(
            error_type="StateError",
            message=message,
            retryable=retryable,
        )
        
        if retryable and self.context.retry_count < self.config.max_retries:
            self.context.retry_count += 1
            logger.warning(
                f"Retrying ({self.context.retry_count}/{self.config.max_retries}): "
                f"{message}"
            )
            self._transition(State.PREPARING_REQUEST)
        else:
            logger.error(f"Error (not retrying): {message}")
            self._transition(State.ERROR)

    def _handle_error_state(self) -> str:
        """Generate error response for the user."""
        error = self.context.last_error
        if error:
            return f"I encountered an error: {error.message}. Please try again."
        return "An unexpected error occurred. Please try again."

    def _get_final_response(self) -> str:
        """Get the final response to return to the user."""
        response = self.context.last_response
        if response:
            return response.content
        
        # Fallback: get last assistant message
        for msg in reversed(self.context.conversation_history):
            if msg.role == "assistant":
                return msg.content
        
        return "I wasn't able to generate a response."

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def get_state(self) -> State:
        """Get current state."""
        return self.context.current_state

    def get_context(self) -> StateContext:
        """Get full context (for debugging/inspection)."""
        return self.context

    def get_stats(self) -> dict[str, Any]:
        """Get statistics about the current session."""
        return {
            "current_state": self.context.current_state.name,
            "message_count": len(self.context.conversation_history),
            "retry_count": self.context.retry_count,
            "has_error": self.context.last_error is not None,
            "created_at": self.context.created_at.isoformat(),
            "updated_at": self.context.updated_at.isoformat(),
        }
