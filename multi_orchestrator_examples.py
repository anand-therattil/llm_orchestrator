"""
Examples: How to define custom states and transitions.

This file shows multiple patterns for creating your own FSM workflows.
"""

import asyncio
import logging
from enum import Enum, auto
from typing import Any

from fsm_core import FlexibleFSM, FSMBuilder, FSMContext

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# PATTERN 1: Direct FSM Construction
# =============================================================================

def example_direct_construction():
    """
    Build FSM step by step with explicit method calls.
    Best for: Dynamic FSMs, configuration-driven setups.
    """
    
    class States(Enum):
        A = auto()
        B = auto()
        C = auto()
        D = auto()
    
    # Create FSM with initial state
    fsm = FlexibleFSM(initial_state=States.A)
    
    # Add states with handlers
    async def handler_a(ctx):
        print("In state A")
        ctx.set("visited_a", True)
    
    async def handler_b(ctx):
        print("In state B")
        ctx.set("visited_b", True)
    
    fsm.add_state(States.A, handler=handler_a)
    fsm.add_state(States.B, handler=handler_b)
    fsm.add_state(States.C)
    fsm.add_state(States.D, is_terminal=True)
    
    # Add transitions
    fsm.add_transition(States.A, States.B)
    fsm.add_transition(States.B, States.C)
    fsm.add_transition(States.C, States.D)
    
    return fsm


# =============================================================================
# PATTERN 2: Builder Pattern (Fluent API)
# =============================================================================

def example_builder_pattern():
    """
    Use the fluent builder for cleaner configuration.
    Best for: Static FSMs, readable configuration.
    """
    
    class States(Enum):
        INIT = auto()
        LOADING = auto()
        PROCESSING = auto()
        SAVING = auto()
        DONE = auto()
        ERROR = auto()
    
    async def load(ctx):
        print("Loading...")
        ctx.set("loaded", True)
    
    async def process(ctx):
        print("Processing...")
        ctx.set("processed", True)
    
    async def save(ctx):
        print("Saving...")
        # Simulate possible failure
        import random
        if random.random() < 0.3:
            ctx.set("error", "Save failed")
    
    def has_error(ctx) -> bool:
        return ctx.get("error") is not None
    
    def no_error(ctx) -> bool:
        return not has_error(ctx)
    
    fsm = (FSMBuilder(States.INIT)
        .state(States.INIT)
            .transition_to(States.LOADING)
        
        .state(States.LOADING)
            .handler(load)
            .transition_to(States.PROCESSING)
        
        .state(States.PROCESSING)
            .handler(process)
            .transition_to(States.SAVING)
        
        .state(States.SAVING)
            .handler(save)
            .transition_to(States.ERROR, guard=has_error, priority=10)
            .transition_to(States.DONE, guard=no_error)
        
        .state(States.DONE)
            .terminal()
        
        .state(States.ERROR)
            .terminal()
        
        .build()
    )
    
    return fsm


# =============================================================================
# PATTERN 3: Configuration Dictionary
# =============================================================================

def example_from_config():
    """
    Build FSM from a configuration dictionary.
    Best for: External configuration files, non-technical users.
    """
    
    class States(Enum):
        START = auto()
        STEP1 = auto()
        STEP2 = auto()
        STEP3 = auto()
        END = auto()
    
    # This could come from JSON, YAML, database, etc.
    config = {
        "initial_state": "START",
        "states": {
            "START": {
                "transitions": ["STEP1"],
                "terminal": False
            },
            "STEP1": {
                "transitions": ["STEP2"],
                "terminal": False
            },
            "STEP2": {
                "transitions": ["STEP3", "END"],  # Multiple options
                "terminal": False
            },
            "STEP3": {
                "transitions": ["END"],
                "terminal": False
            },
            "END": {
                "transitions": [],
                "terminal": True
            }
        }
    }
    
    # Build FSM from config
    initial = States[config["initial_state"]]
    fsm = FlexibleFSM(initial_state=initial)
    
    for state_name, state_config in config["states"].items():
        state = States[state_name]
        fsm.add_state(state, is_terminal=state_config.get("terminal", False))
        
        for target_name in state_config.get("transitions", []):
            target = States[target_name]
            fsm.add_transition(state, target)
    
    return fsm


# =============================================================================
# PATTERN 4: Branching with Guards
# =============================================================================

def example_branching():
    """
    Complex branching based on conditions.
    Best for: Decision trees, validation flows.
    """
    
    class States(Enum):
        CHECK_INPUT = auto()
        VALID_PATH = auto()
        INVALID_PATH = auto()
        PREMIUM_PATH = auto()
        STANDARD_PATH = auto()
        COMPLETE = auto()
    
    # Guard functions
    def is_valid(ctx) -> bool:
        return ctx.get("input_valid", False)
    
    def is_invalid(ctx) -> bool:
        return not is_valid(ctx)
    
    def is_premium(ctx) -> bool:
        return ctx.get("user_tier") == "premium"
    
    def is_standard(ctx) -> bool:
        return not is_premium(ctx)
    
    # Handlers
    async def check_input(ctx):
        # Validate input
        user_input = ctx.get("user_input", "")
        ctx.set("input_valid", len(user_input) > 0)
    
    async def handle_valid(ctx):
        print("Input is valid, checking user tier...")
    
    async def handle_invalid(ctx):
        print("Invalid input!")
        ctx.set("error", "Please provide valid input")
    
    async def premium_processing(ctx):
        print("Premium user - extra features enabled")
        ctx.set("result", "premium_result")
    
    async def standard_processing(ctx):
        print("Standard user processing")
        ctx.set("result", "standard_result")
    
    fsm = (FSMBuilder(States.CHECK_INPUT)
        .state(States.CHECK_INPUT)
            .handler(check_input)
            # Higher priority = checked first
            .transition_to(States.INVALID_PATH, guard=is_invalid, priority=10)
            .transition_to(States.VALID_PATH, guard=is_valid)
        
        .state(States.VALID_PATH)
            .handler(handle_valid)
            .transition_to(States.PREMIUM_PATH, guard=is_premium, priority=10)
            .transition_to(States.STANDARD_PATH, guard=is_standard)
        
        .state(States.INVALID_PATH)
            .handler(handle_invalid)
            .terminal()
        
        .state(States.PREMIUM_PATH)
            .handler(premium_processing)
            .transition_to(States.COMPLETE)
        
        .state(States.STANDARD_PATH)
            .handler(standard_processing)
            .transition_to(States.COMPLETE)
        
        .state(States.COMPLETE)
            .terminal()
        
        .build()
    )
    
    return fsm


# =============================================================================
# PATTERN 5: Loops and Cycles
# =============================================================================

def example_loops():
    """
    FSM with loops/cycles for iterative processing.
    Best for: Retry logic, pagination, batch processing.
    """
    
    class States(Enum):
        INIT = auto()
        FETCH_BATCH = auto()
        PROCESS_BATCH = auto()
        CHECK_MORE = auto()
        FINALIZE = auto()
        DONE = auto()
    
    async def fetch_batch(ctx):
        page = ctx.get("current_page", 0)
        print(f"Fetching batch {page}...")
        
        # Simulate getting data
        total_pages = 3
        ctx.set("batch_data", [f"item_{page}_{i}" for i in range(5)])
        ctx.set("current_page", page + 1)
        ctx.set("has_more", page + 1 < total_pages)
    
    async def process_batch(ctx):
        batch = ctx.get("batch_data", [])
        print(f"Processing {len(batch)} items...")
        
        # Accumulate results
        all_results = ctx.get("all_results", [])
        all_results.extend([f"processed_{item}" for item in batch])
        ctx.set("all_results", all_results)
    
    def has_more(ctx) -> bool:
        return ctx.get("has_more", False)
    
    def no_more(ctx) -> bool:
        return not has_more(ctx)
    
    async def finalize(ctx):
        results = ctx.get("all_results", [])
        print(f"Finalizing {len(results)} total items")
    
    fsm = (FSMBuilder(States.INIT)
        .state(States.INIT)
            .transition_to(States.FETCH_BATCH)
        
        .state(States.FETCH_BATCH)
            .handler(fetch_batch)
            .transition_to(States.PROCESS_BATCH)
        
        .state(States.PROCESS_BATCH)
            .handler(process_batch)
            .transition_to(States.CHECK_MORE)
        
        .state(States.CHECK_MORE)
            # Loop back if more data
            .transition_to(States.FETCH_BATCH, guard=has_more, priority=10)
            .transition_to(States.FINALIZE, guard=no_more)
        
        .state(States.FINALIZE)
            .handler(finalize)
            .transition_to(States.DONE)
        
        .state(States.DONE)
            .terminal()
        
        .build()
    )
    
    return fsm


# =============================================================================
# PATTERN 6: Parallel Paths (Simulated)
# =============================================================================

def example_parallel_merge():
    """
    FSM that simulates parallel work with a merge point.
    Best for: Fan-out/fan-in patterns.
    
    Note: True parallelism requires running multiple FSMs.
    This pattern shows sequential simulation.
    """
    
    class States(Enum):
        START = auto()
        TASK_A = auto()
        TASK_B = auto()
        TASK_C = auto()
        MERGE = auto()
        COMPLETE = auto()
    
    async def run_task_a(ctx):
        print("Running Task A...")
        await asyncio.sleep(0.1)
        ctx.set("result_a", "A done")
        tasks_done = ctx.get("tasks_done", [])
        tasks_done.append("A")
        ctx.set("tasks_done", tasks_done)
    
    async def run_task_b(ctx):
        print("Running Task B...")
        await asyncio.sleep(0.1)
        ctx.set("result_b", "B done")
        tasks_done = ctx.get("tasks_done", [])
        tasks_done.append("B")
        ctx.set("tasks_done", tasks_done)
    
    async def run_task_c(ctx):
        print("Running Task C...")
        await asyncio.sleep(0.1)
        ctx.set("result_c", "C done")
        tasks_done = ctx.get("tasks_done", [])
        tasks_done.append("C")
        ctx.set("tasks_done", tasks_done)
    
    def a_not_done(ctx) -> bool:
        return "A" not in ctx.get("tasks_done", [])
    
    def b_not_done(ctx) -> bool:
        return "B" not in ctx.get("tasks_done", [])
    
    def c_not_done(ctx) -> bool:
        return "C" not in ctx.get("tasks_done", [])
    
    def all_done(ctx) -> bool:
        done = ctx.get("tasks_done", [])
        return "A" in done and "B" in done and "C" in done
    
    async def merge_results(ctx):
        a = ctx.get("result_a")
        b = ctx.get("result_b")
        c = ctx.get("result_c")
        ctx.set("merged", f"{a} + {b} + {c}")
        print(f"Merged: {ctx.get('merged')}")
    
    # Start -> A -> B -> C -> Merge -> Complete
    # (Sequential simulation of parallel)
    fsm = (FSMBuilder(States.START)
        .state(States.START)
            .transition_to(States.TASK_A)
        
        .state(States.TASK_A)
            .handler(run_task_a)
            .transition_to(States.TASK_B)
        
        .state(States.TASK_B)
            .handler(run_task_b)
            .transition_to(States.TASK_C)
        
        .state(States.TASK_C)
            .handler(run_task_c)
            .transition_to(States.MERGE)
        
        .state(States.MERGE)
            .handler(merge_results)
            .transition_to(States.COMPLETE)
        
        .state(States.COMPLETE)
            .terminal()
        
        .build()
    )
    
    return fsm


# =============================================================================
# PATTERN 7: Dynamic State Addition
# =============================================================================

async def example_dynamic_states():
    """
    Add states and transitions at runtime.
    Best for: Plugin systems, user-defined workflows.
    """
    
    class States(Enum):
        MAIN = auto()
        PLUGIN_A = auto()
        PLUGIN_B = auto()
        END = auto()
    
    # Start with minimal FSM
    fsm = FlexibleFSM(States.MAIN)
    fsm.add_state(States.MAIN)
    fsm.add_state(States.END, is_terminal=True)
    fsm.add_transition(States.MAIN, States.END)  # Default path
    
    print("Initial FSM:")
    print(fsm.visualize())
    
    # Dynamically add a plugin
    def add_plugin(fsm, plugin_state, handler):
        # Remove direct MAIN -> END transition
        fsm._transitions[States.MAIN] = [
            t for t in fsm._transitions.get(States.MAIN, [])
            if t.to_state != States.END
        ]
        
        # Add: MAIN -> PLUGIN -> END
        fsm.add_state(plugin_state, handler=handler)
        fsm.add_transition(States.MAIN, plugin_state)
        fsm.add_transition(plugin_state, States.END)
    
    async def plugin_a_handler(ctx):
        print("Plugin A executing...")
        ctx.set("plugin_a_ran", True)
    
    add_plugin(fsm, States.PLUGIN_A, plugin_a_handler)
    
    print("\nAfter adding Plugin A:")
    print(fsm.visualize())
    
    # Run it
    context = FSMContext()
    await fsm.run(context)
    print(f"Plugin A ran: {context.get('plugin_a_ran')}")


# =============================================================================
# Run all examples
# =============================================================================

async def main():
    print("\n" + "=" * 60)
    print("PATTERN 1: Direct Construction")
    print("=" * 60)
    fsm1 = example_direct_construction()
    print(fsm1.visualize())
    await fsm1.run()
    
    print("\n" + "=" * 60)
    print("PATTERN 2: Builder Pattern")
    print("=" * 60)
    fsm2 = example_builder_pattern()
    print(fsm2.visualize())
    await fsm2.run()
    
    print("\n" + "=" * 60)
    print("PATTERN 3: From Config")
    print("=" * 60)
    fsm3 = example_from_config()
    print(fsm3.visualize())
    
    print("\n" + "=" * 60)
    print("PATTERN 4: Branching")
    print("=" * 60)
    fsm4 = example_branching()
    print(fsm4.visualize())
    
    # Test with premium user
    ctx = FSMContext()
    ctx.set("user_input", "hello")
    ctx.set("user_tier", "premium")
    await fsm4.run(ctx)
    print(f"Result: {ctx.get('result')}")
    
    print("\n" + "=" * 60)
    print("PATTERN 5: Loops")
    print("=" * 60)
    fsm5 = example_loops()
    print(fsm5.visualize())
    await fsm5.run()
    
    print("\n" + "=" * 60)
    print("PATTERN 6: Parallel (Simulated)")
    print("=" * 60)
    fsm6 = example_parallel_merge()
    print(fsm6.visualize())
    await fsm6.run()
    
    print("\n" + "=" * 60)
    print("PATTERN 7: Dynamic States")
    print("=" * 60)
    await example_dynamic_states()


if __name__ == "__main__":
    asyncio.run(main())
