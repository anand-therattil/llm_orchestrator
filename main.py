"""
Main entry point - demonstrates the LLM FSM system.

This script shows how to use the State Manager with TinyLlama.
"""

import asyncio
import logging
from state_manager import StateManager, StateManagerConfig
from llm_handler import LLMConfig
from tools import register_all_tools
from types1 import State

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def interactive_chat():
    """Run an interactive chat session."""
    
    # Configure the system
    llm_config = LLMConfig(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device="auto",  # Will use GPU if available, else CPU
    )
    
    manager_config = StateManagerConfig(
        system_prompt=(
            "You are a helpful AI assistant. You can help with general questions, "
            "perform calculations, tell the time, and search for information. "
            "Be concise and friendly in your responses."
        ),
        max_retries=3,
        llm_config=llm_config,
    )
    
    # Create and initialize the state manager
    manager = StateManager(manager_config)
    
    # Register state change callback for visibility
    def on_state_change(old_state: State, new_state: State):
        print(f"  [State: {old_state.name} → {new_state.name}]")
    
    manager.on_state_change(on_state_change)
    
    # Register tools (optional)
    register_all_tools(manager)
    
    print("=" * 60)
    print("LLM FSM Chat - Powered by TinyLlama")
    print("=" * 60)
    print("Initializing... (this may take a moment to load the model)")
    print()
    
    try:
        await manager.initialize()
        
        print("Ready! Type 'quit' to exit, 'clear' to reset conversation.")
        print("=" * 60)
        print()
        
        while True:
            # Get user input
            try:
                user_input = input("You: ").strip()
            except EOFError:
                break
            
            if not user_input:
                continue
            
            if user_input.lower() == "quit":
                print("\nGoodbye!")
                break
            
            if user_input.lower() == "clear":
                manager.clear_history()
                print("\n[Conversation cleared]\n")
                continue
            
            if user_input.lower() == "stats":
                stats = manager.get_stats()
                print("\n--- Session Stats ---")
                for key, value in stats.items():
                    print(f"  {key}: {value}")
                print("-------------------\n")
                continue
            
            # Process the input
            print()
            response = await manager.process_input(user_input)
            print(f"\nAssistant: {response}\n")
            
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    finally:
        await manager.shutdown()


async def simple_example():
    """Simple one-shot example without interactive loop."""
    
    manager = StateManager()
    
    try:
        await manager.initialize()
        
        # Single query
        response = await manager.process_input(
            "What is the capital of France? Answer in one sentence."
        )
        print(f"Response: {response}")
        
    finally:
        await manager.shutdown()


async def multi_turn_example():
    """Example showing multi-turn conversation."""
    
    manager = StateManager(StateManagerConfig(
        system_prompt="You are a helpful assistant. Keep responses brief."
    ))
    
    try:
        await manager.initialize()
        
        # Multi-turn conversation
        questions = [
            "Hi! What's your name?",
            "Can you explain what machine learning is?",
            "Can you give me a simple example?",
            "Thanks! That was helpful.",
        ]
        
        for question in questions:
            print(f"User: {question}")
            response = await manager.process_input(question)
            print(f"Assistant: {response}\n")
            
    finally:
        await manager.shutdown()


def main():
    """Entry point."""
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "simple":
            asyncio.run(simple_example())
        elif mode == "multi":
            asyncio.run(multi_turn_example())
        else:
            print(f"Unknown mode: {mode}")
            print("Usage: python main.py [simple|multi|chat]")
    else:
        # Default: interactive chat
        asyncio.run(interactive_chat())


if __name__ == "__main__":
    main()
