import gradio as gr
import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, Any
import traceback

# Import your agent components (adjust imports based on your file structure)
from agent import MultiToolLLMAgent
from module import get_default_tools
from evaluation import AgentEvaluator

# Mock LLM client for demo (replace with actual client)
class MockLLMClient:
    """Mock LLM client for demonstration purposes"""
    
    def __init__(self):
        self.chat = self
        self.completions = self
    
    async def create(self, model: str, messages: list, temperature: float = 0.1):
        """Mock LLM API call"""
        user_message = messages[-1]["content"]
        
        # Simple mock responses based on content
        if "PLAN:" in user_message or "plan" in user_message.lower():
            response = """
PLAN:
1. Search for information - Tool: web_search
2. Process the data - Tool: calculator
3. Generate final response
"""
        elif "TOOL_CALL:" in user_message:
            response = "TOOL_CALL: web_search\nPARAMETERS: {\"query\": \"example search\"}"
        else:
            response = f"Based on the available information and tools, I can help you with: {user_message[:100]}... Let me search for current information and provide calculations as needed."
        
        # Mock response object
        class MockResponse:
            def __init__(self, content):
                self.choices = [type('obj', (object,), {
                    'message': type('obj', (object,), {'content': content})
                })]
        
        return MockResponse(response)

class AgentDemoApp:
    """Gradio demo application for the Multi-Tool LLM Agent"""
    
    def __init__(self, provider="openai", model="gpt-4"):
        tools = get_default_tools()
        self.llm_client = LLMClientWrapper(provider=provider, model=model)
        self.agent = MultiToolLLMAgent(
            llm_client=self.llm_client,
            tools=tools,
            max_retries=3
        )
        self.chat_history = []
        
    def setup_logging(self):
        """Setup logging for the demo"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    async def process_query(self, message, history):
        """Process a user query with the real MultiToolLLMAgent"""
        if not message.strip():
            return history, ""

        try:
            # Add user message to chat history
            history.append({"role": "user", "content": message})

            # Run the agent
            self.logger.info(f"Processing query: {message}")
            result = await self.agent.execute_task(message)

            # Format the response
            if result.get("success", False):
                response = result["response"]

                tools_used = result.get("tools_used", [])
                exec_time = result.get("execution_time", 0)

                tools_info = f"\n\n🔧 Tools used: {', '.join(tools_used) if tools_used else 'None'}"
                time_info = f"\n⏱️ Execution time: {exec_time:.1f}s"

                # Show subgoal results if available
                subgoal_results = result.get("subgoal_results", [])
                if subgoal_results:
                    subgoal_summary = "\n\n### Subgoal Results:\n"
                    for i, r in enumerate(subgoal_results, 1):
                        if r.success:
                            subgoal_summary += f"✅ Step {i} ({r.tool_used}): {r.result}\n"
                        else:
                            subgoal_summary += f"❌ Step {i} ({r.tool_used}): {r.error_message}\n"
                else:
                    subgoal_summary = ""

                full_response = response + tools_info + time_info + subgoal_summary
            else:
                full_response = f"❌ Error: {result.get('error', 'Unknown error')}"

            # Add agent response to history
            history.append({"role": "assistant", "content": full_response})
            return history, ""

        except Exception as e:
            self.logger.error(f"Error during query processing: {e}", exc_info=True)
            error_response = f"❌ I encountered an error: {str(e)}"
            history.append({"role": "assistant", "content": error_response})
            return history, ""

    
    def format_response(self, result: Dict[str, Any]) -> str:
        """Format the agent response for display"""
        if not result.get("success", False):
            return f"❌ **Error:** {result.get('error', 'Unknown error occurred')}"
        
        response_parts = []
        
        # Main response
        main_response = result.get("response", "No response generated")
        response_parts.append(f"**Response:** {main_response}")
        
        # Tools used
        tools_used = result.get("tools_used", [])
        if tools_used:
            tools_str = ", ".join(tools_used)
            response_parts.append(f"🔧 **Tools Used:** {tools_str}")
        
        # Execution details
        exec_time = result.get("execution_time", 0)
        response_parts.append(f"⏱️ **Execution Time:** {exec_time:.2f}s")
        
        # Subgoal details (if available)
        subgoal_results = result.get("subgoal_results", [])
        if subgoal_results:
            successful_subgoals = sum(1 for r in subgoal_results if r.success)
            response_parts.append(f"📋 **Subgoals:** {successful_subgoals}/{len(subgoal_results)} completed")
        
        return "\n\n".join(response_parts)
    
    def get_memory_status(self) -> str:
        """Get current memory status"""
        memory_summary = self.agent.get_memory_summary()
        
        status_parts = [
            f"**Short-term Memory:** {memory_summary['short_term_items']} items",
            f"**Long-term Memory:** {memory_summary['long_term_items']} items",
            f"**Success Rate:** {memory_summary['successful_tasks']}/{memory_summary['total_tasks']} tasks"
        ]
        
        recent_tasks = memory_summary.get('recent_tasks', [])
        if recent_tasks:
            status_parts.append(f"**Recent Tasks:** {', '.join(recent_tasks[:3])}")
        
        return "\n".join(status_parts)
    
    def get_available_tools(self) -> str:
        """Get list of available tools"""
        tool_descriptions = []
        for tool_name, tool in self.tools.items():
            tool_descriptions.append(f"**{tool_name}:** {tool.description}")
        
        return "\n".join(tool_descriptions)
    
    async def run_evaluation(self) -> str:
        """Run the evaluation suite"""
        try:
            self.logger.info("Starting evaluation...")
            report = await self.evaluator.run_full_evaluation()
            return report["summary"]
        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}\n\n{traceback.format_exc()}"
            self.logger.error(error_msg)
            return error_msg
    
    def export_chat_history(self) -> str:
        """Export chat history as JSON"""
        if not self.chat_history:
            return "No chat history to export."
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chat_history_{timestamp}.json"
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.chat_history, f, indent=2, ensure_ascii=False)
            
            return f"Chat history exported to {filename}"
            
        except Exception as e:
            return f"Export failed: {str(e)}"
    
    def create_interface(self):
        """Create and configure the Gradio interface"""
        
        # Custom CSS for better styling
        css = """
        .gradio-container {
            font-family: 'Arial', sans-serif;
        }
        .chatbot {
            height: 600px !important;
        }
        .tool-info {
            background-color: #f0f0f0;
            padding: 10px;
            border-radius: 5px;
            margin: 5px 0;
        }
        """
        
        with gr.Blocks(css=css, title="Multi-Tool LLM Agent Demo") as interface:
            gr.Markdown(
                """
                # 🤖 Multi-Tool LLM Agent Demo
                
                This interactive demo showcases an autonomous LLM agent that can:
                - 🔍 Search the web for information
                - 🧮 Perform complex calculations  
                - 💻 Execute Python code
                - 📄 Summarize documents and URLs
                
                **Try asking complex questions that require multiple tools!**
                """
            )
            
            with gr.Tab("💬 Chat Interface"):
                chatbot = gr.Chatbot(
                    label="Agent Conversation",
                    height=600,
                    show_label=True
                )
                
                with gr.Row():
                    query_input = gr.Textbox(
                        label="Your Query",
                        placeholder="Ask me anything! Try: 'What's the population of Tokyo and what percentage is that of Japan?'",
                        lines=2,
                        scale=4
                    )
                    submit_btn = gr.Button("Send", variant="primary", scale=1)
                
                # Example queries
                with gr.Row():
                    gr.Examples(
                        examples=[
                            "What is 15% of 2,847 plus the square root of 144?",
                            "Write Python code to calculate the factorial of 10",
                            "Find the latest news about renewable energy and summarize the key points",
                            "Calculate how much I would save in a year if I reduce my monthly expenses by 8% from $2,500",
                            "Research quantum computing developments and explain the basic concepts"
                        ],
                        inputs=query_input,
                        label="Example Queries"
                    )
                
                # Clear chat button
                clear_btn = gr.Button("Clear Chat", variant="secondary")
                
                # Event handlers
                def process_query_sync(query, history):
                    """Synchronous wrapper for async query processing"""
                    return asyncio.run(self.process_query(query, history))
                
                submit_btn.click(
                    process_query_sync,
                    inputs=[query_input, chatbot],
                    outputs=[chatbot, query_input]
                )
                
                query_input.submit(
                    process_query_sync,
                    inputs=[query_input, chatbot],
                    outputs=[chatbot, query_input]
                )
                
                clear_btn.click(
                    lambda: ([], []),
                    outputs=[chatbot, query_input]
                )
            
            with gr.Tab("🔧 Tools & Status"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Available Tools")
                        tools_info = gr.Markdown(
                            self.get_available_tools(),
                            elem_classes=["tool-info"]
                        )
                    
                    with gr.Column():
                        gr.Markdown("### Agent Memory Status")
                        memory_status = gr.Markdown(
                            self.get_memory_status(),
                            elem_classes=["tool-info"]
                        )
                        
                        refresh_status_btn = gr.Button("Refresh Status", variant="secondary")
                        refresh_status_btn.click(
                            self.get_memory_status,
                            outputs=memory_status
                        )
            
            with gr.Tab("📊 Evaluation"):
                gr.Markdown(
                    """
                    ### Agent Performance Evaluation
                    
                    Run standardized benchmarks to evaluate the agent's performance across different types of tasks.
                    The evaluation covers:
                    - Tool selection accuracy
                    - Task completion rate  
                    - Response quality
                    - Execution efficiency
                    """
                )
                
                with gr.Row():
                    run_eval_btn = gr.Button("Run Evaluation Suite", variant="primary")
                    export_btn = gr.Button("Export Chat History", variant="secondary")
                
                eval_output = gr.Textbox(
                    label="Evaluation Results",
                    lines=20,
                    max_lines=30,
                    interactive=False
                )
                
                export_output = gr.Textbox(
                    label="Export Status",
                    lines=2,
                    interactive=False
                )
                
                def run_evaluation_sync():
                    """Synchronous wrapper for async evaluation"""
                    return asyncio.run(self.run_evaluation())
                
                run_eval_btn.click(
                    run_evaluation_sync,
                    outputs=eval_output
                )
                
                export_btn.click(
                    self.export_chat_history,
                    outputs=export_output
                )
            
            with gr.Tab("📚 Documentation"):
                gr.Markdown(
                    """
                    ## How to Use the Multi-Tool Agent
                    
                    ### Query Types
                    
                    **🔍 Research Queries**
                    - "What are the latest developments in artificial intelligence?"
                    - "Find information about climate change impacts in 2024"
                    - "Search for renewable energy statistics"
                    
                    **🧮 Mathematical Calculations**  
                    - "Calculate 15% of 2,847 plus the square root of 144"
                    - "What's the compound interest on $10,000 at 5% for 10 years?"
                    - "Find the area of a circle with radius 7.5 meters"
                    
                    **💻 Code Execution**
                    - "Write Python code to sort a list of numbers"
                    - "Generate the first 20 prime numbers using Python"
                    - "Create a function to calculate factorial"
                    
                    **📄 Document Analysis**
                    - "Summarize the content at [URL]"
                    - "Analyze this text: [paste text here]"
                    - "Extract key points from this document"
                    
                    **🔄 Multi-Step Tasks**
                    - "Research Tokyo's population, then calculate what percentage it represents of Japan's total population"
                    - "Find current Bitcoin price and calculate profit from a $1000 investment made last year"
                    - "Search for Python tutorials and create example code for beginners"
                    
                    ### Agent Capabilities
                    
                    The agent can:
                    - Break down complex tasks into manageable steps
                    - Select appropriate tools automatically
                    - Handle errors and retry failed operations
                    - Remember previous interactions for context
                    - Provide detailed explanations of its reasoning
                    
                    ### Tool Descriptions
                    
                    **Web Search Tool**
                    - Searches the internet for current information
                    - Uses DuckDuckGo API for reliable results
                    - Returns relevant snippets and source URLs
                    
                    **Calculator Tool** 
                    - Performs mathematical calculations
                    - Supports complex expressions and functions
                    - Safe evaluation with security restrictions
                    
                    **Code Executor Tool**
                    - Runs Python code in a safe environment
                    - Supports data processing and analysis
                    - Limited to safe operations for security
                    
                    **Document Summarizer Tool**
                    - Summarizes text content or web pages
                    - Extracts key information automatically
                    - Adjustable summary length
                    
                    ### Tips for Best Results
                    
                    1. **Be Specific**: Clear, detailed queries get better results
                    2. **Multi-Step Tasks**: The agent excels at complex, multi-part questions
                    3. **Context Matters**: Reference previous conversations when relevant
                    4. **Error Recovery**: The agent will retry failed operations automatically
                    5. **Evaluation**: Use the evaluation tab to test agent performance
                    
                    ### Technical Architecture
                    
                    ```
                    User Query → Task Planner → Tool Router → Tool Execution → Response Synthesis
                                      ↓                ↓
                                Memory Module ← Result Storage
                    ```
                    
                    The agent uses:
                    - **Task Planner**: Breaks queries into subgoals
                    - **Tool Router**: Selects appropriate tools for each subgoal  
                    - **Memory Module**: Stores short and long-term interaction history
                    - **Error Handler**: Manages failures and retries
                    - **Response Synthesizer**: Combines results into coherent answers
                    """
                )
        
        return interface
    
    def launch(self, **kwargs):
        """Launch the Gradio interface"""
        interface = self.create_interface()
        
        # Default launch parameters
        launch_params = {
            "server_name": "0.0.0.0",
            "server_port": 7860,
            "share": False,
            "debug": True
        }
        
        # Override with user parameters
        launch_params.update(kwargs)
        
        self.logger.info(f"Launching demo app on {launch_params['server_name']}:{launch_params['server_port']}")
        interface.launch(**launch_params)

# Example usage and main entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Tool LLM Agent Demo")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind to")
    parser.add_argument("--share", action="store_true", help="Create public link")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    # Create and launch the demo app
    demo = AgentDemoApp()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        debug=args.debug
    )

# Additional utility functions for the demo
def create_sample_interactions():
    """Create sample interaction logs for demonstration"""
    sample_logs = [
        {
            "timestamp": "2024-01-15T10:30:00",
            "query": "What's the population of Tokyo and what percentage is that of Japan?",
            "tools_used": ["web_search", "calculator"],
            "execution_steps": [
                {"step": 1, "tool": "web_search", "action": "Search for Tokyo population"},
                {"step": 2, "tool": "web_search", "action": "Search for Japan total population"},
                {"step": 3, "tool": "calculator", "action": "Calculate percentage: 14000000 / 125000000 * 100"}
            ],
            "result": "Tokyo has approximately 14 million people, which represents about 11.2% of Japan's total population of 125 million.",
            "success": True,
            "execution_time": 3.2
        },
        {
            "timestamp": "2024-01-15T10:35:00", 
            "query": "Write Python code to generate Fibonacci numbers",
            "tools_used": ["code_executor"],
            "execution_steps": [
                {"step": 1, "tool": "code_executor", "action": "Generate and execute Fibonacci code"}
            ],
            "result": "Generated Python code that creates the first 20 Fibonacci numbers: [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181]",
            "success": True,
            "execution_time": 1.8
        }
    ]
    
    return sample_logs

def save_sample_logs():
    """Save sample interaction logs to file"""
    logs = create_sample_interactions()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"sample_interaction_logs_{timestamp}.json"
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)
    
    print(f"Sample interaction logs saved to {filename}")
    return filename