# Flexible FSM for LLM Applications

A configurable Finite State Machine where you define your own states, transitions, and handlers.

## Quick Start

```python
from enum import Enum, auto
from fsm_core import FSMBuilder, FSMContext

# 1. Define your states
class MyStates(Enum):
    START = auto()
    PROCESS = auto()
    DONE = auto()

# 2. Define handlers
async def process_handler(ctx):
    ctx.set("result", "processed!")

# 3. Build the FSM
fsm = (FSMBuilder(MyStates.START)
    .state(MyStates.START)
        .transition_to(MyStates.PROCESS)
    .state(MyStates.PROCESS)
        .handler(process_handler)
        .transition_to(MyStates.DONE)
    .state(MyStates.DONE)
        .terminal()
    .build()
)

# 4. Run it
import asyncio
asyncio.run(fsm.run())
```

## Core Concepts

### States
Any Python Enum can be your states:

```python
class OrderStates(Enum):
    PENDING = auto()
    PAID = auto()
    SHIPPED = auto()
    DELIVERED = auto()
    CANCELLED = auto()
```

### Transitions
Define which state can go to which:

```python
fsm.add_transition(OrderStates.PENDING, OrderStates.PAID)
fsm.add_transition(OrderStates.PENDING, OrderStates.CANCELLED)
fsm.add_transition(OrderStates.PAID, OrderStates.SHIPPED)
```

### Guards (Conditions)
Control when transitions are allowed:

```python
def payment_received(ctx) -> bool:
    return ctx.get("payment_status") == "complete"

def payment_failed(ctx) -> bool:
    return ctx.get("payment_status") == "failed"

fsm.add_transition(
    OrderStates.PENDING, 
    OrderStates.PAID, 
    guard=payment_received,
    priority=10  # Higher priority = checked first
)
fsm.add_transition(
    OrderStates.PENDING, 
    OrderStates.CANCELLED, 
    guard=payment_failed
)
```

### Handlers
Code that runs when entering a state:

```python
async def ship_order(ctx):
    order_id = ctx.get("order_id")
    # Call shipping API
    tracking = await shipping_api.create_shipment(order_id)
    ctx.set("tracking_number", tracking)

fsm.set_handler(OrderStates.SHIPPED, ship_order)
```

### Context
Shared data passed through all states:

```python
ctx = FSMContext()
ctx.set("order_id", "12345")
ctx.set("customer", "john@example.com")

# Access in handlers
def my_handler(ctx):
    order = ctx.get("order_id")
    ctx.set("processed", True)
```

## Patterns

### Pattern 1: Linear Flow
```
START → STEP1 → STEP2 → STEP3 → END
```

```python
fsm = (FSMBuilder(States.START)
    .state(States.START).transition_to(States.STEP1)
    .state(States.STEP1).transition_to(States.STEP2)
    .state(States.STEP2).transition_to(States.STEP3)
    .state(States.STEP3).transition_to(States.END)
    .state(States.END).terminal()
    .build())
```

### Pattern 2: Branching
```
         ┌→ PATH_A → END
CHECK ───┤
         └→ PATH_B → END
```

```python
fsm = (FSMBuilder(States.CHECK)
    .state(States.CHECK)
        .handler(check_input)
        .transition_to(States.PATH_A, guard=condition_a, priority=10)
        .transition_to(States.PATH_B, guard=condition_b)
    .state(States.PATH_A).transition_to(States.END)
    .state(States.PATH_B).transition_to(States.END)
    .state(States.END).terminal()
    .build())
```

### Pattern 3: Loops
```
FETCH → PROCESS → CHECK_MORE ──┐
  ↑                            │
  └────────── (has_more) ──────┘
                  │
                  └── (no_more) → DONE
```

```python
fsm = (FSMBuilder(States.FETCH)
    .state(States.FETCH).handler(fetch).transition_to(States.PROCESS)
    .state(States.PROCESS).handler(process).transition_to(States.CHECK_MORE)
    .state(States.CHECK_MORE)
        .transition_to(States.FETCH, guard=has_more, priority=10)
        .transition_to(States.DONE, guard=no_more)
    .state(States.DONE).terminal()
    .build())
```

### Pattern 4: Error Handling with Retry
```
EXECUTE ──→ ERROR ──→ (can_retry) → EXECUTE
    │         │
    │         └──→ (cannot_retry) → FAILED
    │
    └──→ SUCCESS
```

```python
fsm = (FSMBuilder(States.EXECUTE)
    .state(States.EXECUTE)
        .handler(do_work)
        .transition_to(States.ERROR, guard=has_error, priority=10)
        .transition_to(States.SUCCESS, guard=no_error)
    .state(States.ERROR)
        .handler(increment_retry)
        .transition_to(States.EXECUTE, guard=can_retry, priority=10)
        .transition_to(States.FAILED, guard=cannot_retry)
    .state(States.SUCCESS).terminal()
    .state(States.FAILED).terminal()
    .build())
```

## Files

| File | Description |
|------|-------------|
| `fsm_core.py` | Core FSM engine - FlexibleFSM and FSMBuilder |
| `llm_state_manager.py` | LLM-specific implementation with default states |
| `examples.py` | Multiple patterns and examples |

## LLM Integration

For LLM workflows, use the pre-built `create_default_llm_fsm()` or customize:

```python
from llm_state_manager import create_default_llm_fsm, DefaultLLMStates

# Use defaults
fsm, context = create_default_llm_fsm(system_prompt="You are helpful.")

# Set input and run
context.current_input = "Hello!"
fsm.current_state = DefaultLLMStates.RECEIVING_INPUT
await fsm.run(context)

print(context.last_response)
```

## Advanced Usage

### Callbacks
```python
fsm.on_transition(lambda ctx, old, new: print(f"{old} → {new}"))
fsm.on_error(lambda err, state: log_error(err))
```

### Manual Stepping
```python
# Step through one state at a time
while True:
    next_state = await fsm.step()
    if next_state is None:
        break
    print(f"Now in: {fsm.current_state}")
```

### Force State (Debugging)
```python
fsm.force_state(States.ERROR)  # Bypass transition validation
```

### Inspect
```python
print(fsm.visualize())  # ASCII diagram
print(fsm.get_valid_transitions())  # What can we do next?
print(fsm.get_history())  # Where have we been?
```
