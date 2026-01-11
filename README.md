# LLM FSM - State Manager for LLM Applications

A clean, async Python implementation of a Finite State Machine (FSM) for orchestrating LLM workflows using TinyLlama.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        main.py                               │
│                    (Entry Point)                             │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                   state_manager.py                           │
│                                                              │
│  ┌─────────────────────────────────────────────────────┐    │
│  │                    FSM States                        │    │
│  │                                                      │    │
│  │   IDLE ──► RECEIVING ──► PREPARING ──► AWAITING    │    │
│  │            INPUT         REQUEST       LLM         │    │
│  │                                         │          │    │
│  │                                         ▼          │    │
│  │   COMPLETE ◄── VALIDATING ◄── PROCESSING ◄──┘     │    │
│  │       ▲            │           RESPONSE           │    │
│  │       │            │               │              │    │
│  │       │            ▼               ▼              │    │
│  │       │         ERROR         EXECUTING           │    │
│  │       │                          TOOL             │    │
│  │       │                           │               │    │
│  │       └───────────────────────────┘               │    │
│  └─────────────────────────────────────────────────────┘    │
│                          │                                   │
│                          │ async calls                       │
│                          ▼                                   │
└─────────────────────────────────────────────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                                 ▼
┌──────────────────┐              ┌──────────────────┐
│  llm_handler.py  │              │    tools.py      │
│                  │              │                  │
│  - Load model    │              │  - Calculator    │
│  - Format prompts│              │  - Time          │
│  - Generate      │              │  - Web search    │
│  - Parse response│              │  - Weather       │
└──────────────────┘              └──────────────────┘
          │
          ▼
┌──────────────────┐
│    TinyLlama     │
│   (HuggingFace)  │
└──────────────────┘
```

## Files

| File | Purpose |
|------|---------|
| `types.py` | Shared data structures (States, Messages, Requests, Responses) |
| `llm_handler.py` | LLM communication - knows nothing about business logic |
| `state_manager.py` | FSM orchestrator - owns state transitions and coordination |
| `tools.py` | Example tools the LLM can call |
| `main.py` | Entry point with interactive chat demo |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Interactive Chat

```bash
python main.py
```

### Simple One-Shot

```bash
python main.py simple
```

### Multi-Turn Example

```bash
python main.py multi
```

## Key Design Decisions

### Separation of Concerns

- **State Manager** handles all orchestration logic, state transitions, and tool execution
- **LLM Handler** only knows how to talk to the model - no business logic
- **Types** provide a clear contract between components

### Async Throughout

All LLM calls are async, allowing:
- Non-blocking I/O during model inference
- Concurrent tool execution if needed
- Clean integration with async frameworks (FastAPI, etc.)

### State Machine Benefits

- Clear visibility into system state at any moment
- Easy to add logging, metrics, debugging
- Retry logic isolated to specific states
- Tool execution loop is explicit and controllable

## Extending

### Add a New Tool

```python
# In tools.py or your own module

def my_tool(args: dict) -> str:
    result = do_something(args["input"])
    return str(result)

# Register with state manager
manager.register_tool(
    name="my_tool",
    function=my_tool,
    description="Does something useful",
    parameters={
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "Input value"}
        },
        "required": ["input"]
    }
)
```

### Use a Different Model

```python
from llm_handler import LLMConfig

config = LLMConfig(
    model_name="microsoft/phi-2",  # Or any HuggingFace model
    device="cuda",
    torch_dtype="float16",
)
```

### Customize State Behavior

Subclass `StateManager` and override state handlers:

```python
class CustomStateManager(StateManager):
    def _handle_validation(self) -> State:
        # Add custom validation logic
        response = self.context.last_response
        if "error" in response.content.lower():
            return State.ERROR
        return super()._handle_validation()
```

## State Descriptions

| State | Description |
|-------|-------------|
| IDLE | Waiting for input |
| RECEIVING_INPUT | Processing incoming user message |
| PREPARING_REQUEST | Building LLM request with context |
| AWAITING_LLM | Waiting for LLM response |
| PROCESSING_RESPONSE | Parsing and evaluating response |
| EXECUTING_TOOL | Running a tool requested by LLM |
| VALIDATING | Checking response quality |
| ERROR | Handling failure (may retry) |
| COMPLETE | Response ready for user |
