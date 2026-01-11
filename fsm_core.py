"""
Flexible FSM Core - Define your own states & transitions.

This module provides a configurable state machine where you can:
- Define custom states
- Configure valid transitions
- Attach handlers to states
- Set guards (conditions) on transitions
- Build complex branching flows
"""

import asyncio
import logging
from enum import Enum
from typing import Any, Callable, Optional, TypeVar, Generic
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


# =============================================================================
# Core Types
# =============================================================================

# Generic state type - can be any Enum
S = TypeVar('S', bound=Enum)

# Handler types
StateHandler = Callable[['FSMContext'], Any]  # Sync handler
AsyncStateHandler = Callable[['FSMContext'], Any]  # Async handler
TransitionGuard = Callable[['FSMContext'], bool]  # Condition check
TransitionCallback = Callable[['FSMContext', Enum, Enum], None]  # on transition


@dataclass
class FSMContext:
    """
    Context passed to all handlers and guards.
    Extend this for your specific use case.
    """
    data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.updated_at = datetime.now()
    
    def update(self, **kwargs) -> None:
        self.data.update(kwargs)
        self.updated_at = datetime.now()


@dataclass
class Transition(Generic[S]):
    """Defines a valid transition between states."""
    from_state: S
    to_state: S
    guard: Optional[TransitionGuard] = None  # Condition that must be true
    name: Optional[str] = None  # Optional name for debugging
    priority: int = 0  # Higher priority transitions checked first
    
    def can_transition(self, context: FSMContext) -> bool:
        """Check if this transition is allowed."""
        if self.guard is None:
            return True
        try:
            return self.guard(context)
        except Exception as e:
            logger.error(f"Guard error on {self.name}: {e}")
            return False


@dataclass 
class StateConfig(Generic[S]):
    """Configuration for a single state."""
    state: S
    handler: Optional[AsyncStateHandler] = None  # Called when entering state
    on_enter: Optional[TransitionCallback] = None  # Called on entry
    on_exit: Optional[TransitionCallback] = None  # Called on exit
    is_terminal: bool = False  # If True, FSM stops here
    timeout: Optional[float] = None  # Optional timeout in seconds


class FSMError(Exception):
    """FSM-specific errors."""
    pass


class InvalidTransitionError(FSMError):
    """Raised when attempting an invalid transition."""
    pass


class NoTransitionError(FSMError):
    """Raised when no valid transition exists."""
    pass


# =============================================================================
# Flexible FSM Implementation
# =============================================================================

class FlexibleFSM(Generic[S]):
    """
    A flexible, configurable Finite State Machine.
    
    Usage:
        # Define your states
        class MyStates(Enum):
            START = auto()
            PROCESSING = auto()
            REVIEW = auto()
            APPROVED = auto()
            REJECTED = auto()
            DONE = auto()
        
        # Create FSM
        fsm = FlexibleFSM(initial_state=MyStates.START)
        
        # Add transitions
        fsm.add_transition(MyStates.START, MyStates.PROCESSING)
        fsm.add_transition(MyStates.PROCESSING, MyStates.REVIEW)
        fsm.add_transition(MyStates.REVIEW, MyStates.APPROVED, guard=is_approved)
        fsm.add_transition(MyStates.REVIEW, MyStates.REJECTED, guard=is_rejected)
        
        # Add handlers
        fsm.set_handler(MyStates.PROCESSING, process_handler)
        
        # Run
        await fsm.run(context)
    """
    
    def __init__(
        self,
        initial_state: S,
        context: Optional[FSMContext] = None,
    ):
        self.initial_state = initial_state
        self.current_state = initial_state
        self.context = context or FSMContext()
        
        # State configurations
        self._state_configs: dict[S, StateConfig[S]] = {}
        
        # Transitions indexed by from_state
        self._transitions: dict[S, list[Transition[S]]] = {}
        
        # Global callbacks
        self._on_transition: Optional[TransitionCallback] = None
        self._on_error: Optional[Callable[[Exception, S], None]] = None
        
        # History for debugging
        self._history: list[tuple[S, S, datetime]] = []
        self._max_history = 100
        
    # =========================================================================
    # Configuration API
    # =========================================================================
    
    def add_state(
        self,
        state: S,
        handler: Optional[AsyncStateHandler] = None,
        on_enter: Optional[TransitionCallback] = None,
        on_exit: Optional[TransitionCallback] = None,
        is_terminal: bool = False,
        timeout: Optional[float] = None,
    ) -> 'FlexibleFSM[S]':
        """
        Configure a state with its handler and callbacks.
        Returns self for chaining.
        """
        self._state_configs[state] = StateConfig(
            state=state,
            handler=handler,
            on_enter=on_enter,
            on_exit=on_exit,
            is_terminal=is_terminal,
            timeout=timeout,
        )
        return self
    
    def add_transition(
        self,
        from_state: S,
        to_state: S,
        guard: Optional[TransitionGuard] = None,
        name: Optional[str] = None,
        priority: int = 0,
    ) -> 'FlexibleFSM[S]':
        """
        Add a valid transition between states.
        Returns self for chaining.
        
        Args:
            from_state: Source state
            to_state: Target state
            guard: Optional condition function that must return True
            name: Optional name for debugging
            priority: Higher priority transitions are checked first
        """
        if from_state not in self._transitions:
            self._transitions[from_state] = []
        
        transition = Transition(
            from_state=from_state,
            to_state=to_state,
            guard=guard,
            name=name or f"{from_state.name}->{to_state.name}",
            priority=priority,
        )
        
        self._transitions[from_state].append(transition)
        
        # Sort by priority (highest first)
        self._transitions[from_state].sort(key=lambda t: -t.priority)
        
        return self
    
    def add_transitions(
        self,
        from_state: S,
        to_states: list[S | tuple[S, TransitionGuard]],
    ) -> 'FlexibleFSM[S]':
        """
        Add multiple transitions from one state.
        
        Args:
            from_state: Source state
            to_states: List of target states or (state, guard) tuples
        """
        for item in to_states:
            if isinstance(item, tuple):
                to_state, guard = item
                self.add_transition(from_state, to_state, guard=guard)
            else:
                self.add_transition(from_state, item)
        return self
    
    def set_handler(
        self,
        state: S,
        handler: AsyncStateHandler,
    ) -> 'FlexibleFSM[S]':
        """Set the handler for a state."""
        if state not in self._state_configs:
            self._state_configs[state] = StateConfig(state=state)
        self._state_configs[state].handler = handler
        return self
    
    def set_terminal(self, state: S, is_terminal: bool = True) -> 'FlexibleFSM[S]':
        """Mark a state as terminal (FSM stops when reaching it)."""
        if state not in self._state_configs:
            self._state_configs[state] = StateConfig(state=state)
        self._state_configs[state].is_terminal = is_terminal
        return self
    
    def on_transition(self, callback: TransitionCallback) -> 'FlexibleFSM[S]':
        """Set global callback for all transitions."""
        self._on_transition = callback
        return self
    
    def on_error(self, callback: Callable[[Exception, S], None]) -> 'FlexibleFSM[S]':
        """Set global error handler."""
        self._on_error = callback
        return self
    
    # =========================================================================
    # Runtime API
    # =========================================================================
    
    async def run(self, context: Optional[FSMContext] = None) -> FSMContext:
        """
        Run the FSM until it reaches a terminal state.
        
        Returns the final context.
        """
        if context:
            self.context = context
        
        self.current_state = self.initial_state
        logger.info(f"FSM starting at {self.current_state.name}")
        
        while True:
            # Check if current state is terminal
            config = self._state_configs.get(self.current_state)
            if config and config.is_terminal:
                logger.info(f"Reached terminal state: {self.current_state.name}")
                break
            
            # Execute state handler
            try:
                await self._execute_state()
            except Exception as e:
                if self._on_error:
                    self._on_error(e, self.current_state)
                else:
                    raise
            
            # Find and execute transition
            try:
                next_state = self._find_next_state()
                if next_state is None:
                    logger.warning(f"No transition from {self.current_state.name}")
                    break
                await self._transition_to(next_state)
            except NoTransitionError:
                logger.warning(f"No valid transition from {self.current_state.name}")
                break
            
            # Prevent infinite loops
            await asyncio.sleep(0)
        
        return self.context
    
    async def step(self) -> Optional[S]:
        """
        Execute one step: run current state handler and transition.
        Returns the new state, or None if terminal/no transition.
        """
        config = self._state_configs.get(self.current_state)
        if config and config.is_terminal:
            return None
        
        await self._execute_state()
        
        next_state = self._find_next_state()
        if next_state:
            await self._transition_to(next_state)
            return self.current_state
        return None
    
    async def trigger(self, to_state: S) -> None:
        """
        Manually trigger a transition to a specific state.
        Validates that the transition is allowed.
        """
        if not self._can_transition_to(to_state):
            raise InvalidTransitionError(
                f"Cannot transition from {self.current_state.name} "
                f"to {to_state.name}"
            )
        await self._transition_to(to_state)
    
    def force_state(self, state: S) -> None:
        """Force the FSM into a state (bypasses validation)."""
        logger.warning(f"Forcing state to {state.name}")
        self.current_state = state
    
    def reset(self) -> None:
        """Reset FSM to initial state."""
        self.current_state = self.initial_state
        self.context = FSMContext()
        self._history.clear()
    
    # =========================================================================
    # Internal Methods
    # =========================================================================
    
    async def _execute_state(self) -> None:
        """Execute the handler for the current state."""
        config = self._state_configs.get(self.current_state)
        if not config or not config.handler:
            return
        
        handler = config.handler
        
        # Handle timeout if configured
        if config.timeout:
            try:
                await asyncio.wait_for(
                    self._run_handler(handler),
                    timeout=config.timeout
                )
            except asyncio.TimeoutError:
                logger.error(f"State {self.current_state.name} timed out")
                raise
        else:
            await self._run_handler(handler)
    
    async def _run_handler(self, handler: AsyncStateHandler) -> None:
        """Run a handler, supporting both sync and async."""
        if asyncio.iscoroutinefunction(handler):
            await handler(self.context)
        else:
            # Run sync handler in executor
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, handler, self.context)
    
    def _find_next_state(self) -> Optional[S]:
        """Find the next valid state based on transitions and guards."""
        transitions = self._transitions.get(self.current_state, [])
        
        for transition in transitions:
            if transition.can_transition(self.context):
                logger.debug(f"Selected transition: {transition.name}")
                return transition.to_state
        
        return None
    
    def _can_transition_to(self, to_state: S) -> bool:
        """Check if a specific transition is valid."""
        transitions = self._transitions.get(self.current_state, [])
        for transition in transitions:
            if transition.to_state == to_state:
                return transition.can_transition(self.context)
        return False
    
    async def _transition_to(self, new_state: S) -> None:
        """Execute transition to a new state."""
        old_state = self.current_state
        
        # Call on_exit for old state
        old_config = self._state_configs.get(old_state)
        if old_config and old_config.on_exit:
            old_config.on_exit(self.context, old_state, new_state)
        
        # Update state
        self.current_state = new_state
        
        # Record history
        self._history.append((old_state, new_state, datetime.now()))
        if len(self._history) > self._max_history:
            self._history.pop(0)
        
        # Call global transition callback
        if self._on_transition:
            self._on_transition(self.context, old_state, new_state)
        
        # Call on_enter for new state
        new_config = self._state_configs.get(new_state)
        if new_config and new_config.on_enter:
            new_config.on_enter(self.context, old_state, new_state)
        
        logger.info(f"Transition: {old_state.name} -> {new_state.name}")
    
    # =========================================================================
    # Inspection API
    # =========================================================================
    
    def get_valid_transitions(self) -> list[S]:
        """Get all currently valid next states."""
        transitions = self._transitions.get(self.current_state, [])
        return [
            t.to_state for t in transitions 
            if t.can_transition(self.context)
        ]
    
    def get_all_transitions(self) -> list[Transition[S]]:
        """Get all defined transitions."""
        all_transitions = []
        for transitions in self._transitions.values():
            all_transitions.extend(transitions)
        return all_transitions
    
    def get_history(self) -> list[tuple[S, S, datetime]]:
        """Get transition history."""
        return self._history.copy()
    
    def visualize(self) -> str:
        """Generate a simple text visualization of the FSM."""
        lines = ["FSM Structure:", "=" * 40]
        
        for from_state, transitions in self._transitions.items():
            config = self._state_configs.get(from_state)
            marker = "[T]" if config and config.is_terminal else "   "
            has_handler = "[H]" if config and config.handler else "   "
            
            lines.append(f"\n{marker}{has_handler} {from_state.name}:")
            for t in transitions:
                guard_info = f" (guard: {t.guard.__name__})" if t.guard else ""
                lines.append(f"       └──> {t.to_state.name}{guard_info}")
        
        lines.append("\n" + "=" * 40)
        lines.append("[T] = Terminal state, [H] = Has handler")
        
        return "\n".join(lines)


# =============================================================================
# Builder Pattern for easier configuration
# =============================================================================

class FSMBuilder(Generic[S]):
    """
    Builder pattern for creating FSMs with a fluent API.
    
    Usage:
        fsm = (FSMBuilder(MyStates.START)
            .state(MyStates.START)
                .handler(start_handler)
                .transitions_to(MyStates.PROCESS)
            .state(MyStates.PROCESS)
                .handler(process_handler)
                .transition_to(MyStates.DONE, guard=is_complete)
                .transition_to(MyStates.ERROR, guard=has_error)
            .state(MyStates.DONE)
                .terminal()
            .state(MyStates.ERROR)
                .terminal()
            .build())
    """
    
    def __init__(self, initial_state: S):
        self._initial_state = initial_state
        self._fsm = FlexibleFSM(initial_state)
        self._current_state: Optional[S] = None
    
    def state(self, state: S) -> 'FSMBuilder[S]':
        """Start configuring a state."""
        self._current_state = state
        if state not in self._fsm._state_configs:
            self._fsm.add_state(state)
        return self
    
    def handler(self, handler: AsyncStateHandler) -> 'FSMBuilder[S]':
        """Set handler for current state."""
        if self._current_state:
            self._fsm.set_handler(self._current_state, handler)
        return self
    
    def on_enter(self, callback: TransitionCallback) -> 'FSMBuilder[S]':
        """Set on_enter callback for current state."""
        if self._current_state and self._current_state in self._fsm._state_configs:
            self._fsm._state_configs[self._current_state].on_enter = callback
        return self
    
    def on_exit(self, callback: TransitionCallback) -> 'FSMBuilder[S]':
        """Set on_exit callback for current state."""
        if self._current_state and self._current_state in self._fsm._state_configs:
            self._fsm._state_configs[self._current_state].on_exit = callback
        return self
    
    def terminal(self) -> 'FSMBuilder[S]':
        """Mark current state as terminal."""
        if self._current_state:
            self._fsm.set_terminal(self._current_state)
        return self
    
    def timeout(self, seconds: float) -> 'FSMBuilder[S]':
        """Set timeout for current state."""
        if self._current_state and self._current_state in self._fsm._state_configs:
            self._fsm._state_configs[self._current_state].timeout = seconds
        return self
    
    def transition_to(
        self,
        to_state: S,
        guard: Optional[TransitionGuard] = None,
        priority: int = 0,
    ) -> 'FSMBuilder[S]':
        """Add transition from current state."""
        if self._current_state:
            self._fsm.add_transition(
                self._current_state, 
                to_state, 
                guard=guard,
                priority=priority
            )
        return self
    
    def transitions_to(self, *states: S) -> 'FSMBuilder[S]':
        """Add multiple unconditional transitions from current state."""
        for state in states:
            self.transition_to(state)
        return self
    
    def on_any_transition(self, callback: TransitionCallback) -> 'FSMBuilder[S]':
        """Set global transition callback."""
        self._fsm.on_transition(callback)
        return self
    
    def build(self) -> FlexibleFSM[S]:
        """Build and return the configured FSM."""
        return self._fsm
