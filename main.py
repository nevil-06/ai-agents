#!/usr/bin/env python3
"""
Multi-Tool LLM Agent - Main Application Runner

This file provides the main entry point for the LLM agent system.
It handles configuration, initialization, and provides multiple running modes.

Usage:
    python main.py --mode demo              # Launch Gradio demo
    python main.py --mode cli               # Command line interface  
    python main.py --mode evaluate          # Run evaluation suite
    python main.py --mode interactive       # Interactive Python session
"""

import asyncio
import argparse
import logging
import os
import sys
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Import agent components
from agent import MultiToolLLMAgent
from module import get_default_tools
from evaluation import AgentEvaluator, run_evaluation_example
from frontend import AgentDemoApp

# Load environment variables
load_dotenv()

class AgentConfig:
    """Configuration class for the agent system"""
    
    def __init__(self):
        self.llm_provider = os.getenv("LLM_PROVIDER", "openai")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self.model_name = os.getenv("MODEL_NAME", "gpt-4")
        self.max_retries = int(os.getenv("MAX_RETRIES", "3"))
        self.timeout = int(os.getenv("TIMEOUT", "30"))
        self.debug = os.getenv("DEBUG", "false").lower() == "true"
    
    def validate(self) -> bool:
        """Validate configuration"""
        if self.llm_provider == "openai" and not self.openai_api_key:
            print("❌ OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
            return False
        elif self.llm_provider == "anthropic" and not self.anthropic_api_key:
            print("❌ Anthropic API key not found. Please set ANTHROPIC_API_KEY environment variable.")
            return False
        return True

def setup_logging(debug: bool = False):
    """Setup application logging"""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('agent.log')
        ]
    )

def create_llm_client(config: AgentConfig):
    """Create LLM client based on configuration"""
    if config.llm_provider == "openai":
        try:
            import openai
            client = openai.AsyncOpenAI(api_key=config.openai_api_key)
            return client
        except ImportError:
            print("❌ OpenAI package not installed. Run: pip install openai")
            sys.exit(1)
    
    elif config.llm_provider == "anthropic":
        try:
            import anthropic
            client = anthropic.AsyncAnthropic(api_key=config.anthropic_api_key)
            return client
        except ImportError:
            print("❌ Anthropic package not installed. Run: pip install anthropic")
            sys.exit(1)
    
    else:
        print(f"❌ Unsupported LLM provider: {config.llm_provider}")
        sys.exit(1)

def create_agent(config: AgentConfig) -> MultiToolLLMAgent:
    """Create and initialize the agent"""
    llm_client = create_llm_client(config)
    tools = get_default_tools()
    
    agent = MultiToolLLMAgent(
        llm_client=llm_client,
        tools=tools,
        max_retries=config.max_retries
    )
    
    return agent

async def run_cli_mode(agent: MultiToolLLMAgent):
    """Run agent in command-line interface mode"""
    print("🤖 Multi-Tool LLM Agent - CLI Mode")
    print("Type 'help' for commands, 'quit' to exit\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif user_input.lower() == 'help':
                print("""
Available commands:
- help: Show this help message
- memory: Show agent memory status  
- tools: List available tools
- clear: Clear agent memory
- quit/exit/q: Exit the application

Or ask any question to interact with the agent!
                """)
                continue
            
            elif user_input.lower() == 'memory':
                memory_summary = agent.get_memory_summary()
                print(f"Memory Status: {memory_summary}")
                continue
            
            elif user_input.lower() == 'tools':
                print("Available tools:")
                for name, tool in agent.tools.items():
                    print(f"  - {name}: {tool.description}")
                continue
            
            elif user_input.lower() == 'clear':
                agent.short_term_memory.clear()
                agent.long_term_memory.clear()
                print("🧹 Agent memory cleared!")
                continue
            
            elif not user_input:
                continue
            
            # Process user query
            print("🤔 Thinking...")
            result = await agent.execute_task(user_input)
            
            if result.get("success", False):
                print(f"🤖 Agent: {result['response']}")
                
                # Show execution details
                tools_used = result.get("tools_used", [])
                if tools_used:
                    print(f"🔧 Tools used: {', '.join(tools_used)}")
                
                exec_time = result.get("execution_time", 0)
                print(f"⏱️  Execution time: {exec_time:.2f}s")
            else:
                print(f"❌ Error: {result.get('error', 'Unknown error')}")
            
            print("-" * 50)
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")

async def run_evaluation_mode(agent: MultiToolLLMAgent):
    """Run agent evaluation suite"""
    print("📊 Running Agent Evaluation Suite...")
    
    try:
        report = await run_evaluation_example(agent)
        
        # Save detailed report
        evaluator = AgentEvaluator(agent)
        filename = evaluator.save_evaluation_report(report)
        
        if filename:
            print(f"\n📋 Detailed evaluation report saved to: {filename}")
        
        return report
    
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        logging.error(f"Evaluation error: {e}", exc_info=True)

def run_demo_mode(config: AgentConfig, **kwargs):
    """Run agent in Gradio demo mode"""
    print("🎮 Launching Gradio Demo...")
    
    try:
        # Create demo app (it will create its own agent instance)
        demo = AgentDemoApp()
        demo.launch(**kwargs)
        
    except Exception as e:
        print(f"❌ Demo launch failed: {e}")
        logging.error(f"Demo error: {e}", exc_info=True)

def run_interactive_mode(agent: MultiToolLLMAgent):
    """Run agent in interactive Python session"""
    print("🐍 Interactive Python Session")
    print("Agent available as 'agent' variable")
    print("Tools available as 'tools' variable") 
    print("Type 'exit()' to quit\n")
    
    # Make agent and tools available in interactive session
    import IPython
    from IPython.terminal.embed import embed
    
    tools = agent.tools
    
    # Set up namespace for interactive session
    user_ns = {
        'agent': agent,
        'tools': tools,
        'asyncio': asyncio,
    }
    
    try:
        embed(user_ns=user_ns, colors="neutral")
    except ImportError:
        # Fallback to regular Python REPL
        import code
        code.interact(local=user_ns)

def main():
    """Main application entry point"""
    parser = argparse.ArgumentParser(
        description="Multi-Tool LLM Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode demo --port 8080        # Launch demo on port 8080
  python main.py --mode cli --debug             # CLI mode with debug logging
  python main.py --mode evaluate                # Run evaluation suite
  python main.py --mode interactive             # Interactive Python session
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["demo", "cli", "evaluate", "interactive"],
        default="demo",
        help="Application mode (default: demo)"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    
    # Demo-specific arguments
    parser.add_argument("--host", default="0.0.0.0", help="Demo host (demo mode only)")
    parser.add_argument("--port", type=int, default=7860, help="Demo port (demo mode only)")
    parser.add_argument("--share", action="store_true", help="Create public link (demo mode only)")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.debug)
    logger = logging.getLogger(__name__)
    
    # Load and validate configuration
    config = AgentConfig()
    if not config.validate():
        sys.exit(1)
    
    logger.info(f"Starting Multi-Tool LLM Agent in {args.mode} mode")
    logger.info(f"Using {config.llm_provider} with model {config.model_name}")
    
    try:
        if args.mode == "demo":
            # Demo mode doesn't need async
            run_demo_mode(
                config,
                server_name=args.host,
                server_port=args.port,
                share=args.share,
                debug=args.debug
            )
        
        else:
            # Other modes need agent instance
            agent = create_agent(config)
            
            if args.mode == "cli":
                asyncio.run(run_cli_mode(agent))
            
            elif args.mode == "evaluate":
                asyncio.run(run_evaluation_mode(agent))
            
            elif args.mode == "interactive":
                run_interactive_mode(agent)
    
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Application error: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()