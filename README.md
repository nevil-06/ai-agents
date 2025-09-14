# 🤖 Multi-Tool LLM Agent

A sophisticated autonomous LLM agent that can interpret complex natural language tasks, select appropriate tools, break tasks into subgoals, and execute them intelligently.

## ✨ Features

- **🧠 Intelligent Task Planning**: Breaks down complex queries into manageable subgoals
- **🔧 Multi-Tool Integration**: Web search, calculator, code execution, document summarization
- **🔄 Autonomous Execution**: Self-directed tool selection and task execution
- **📚 Memory Management**: Short-term and long-term memory for context retention
- **🛡️ Error Handling**: Automatic retry mechanisms and failure recovery
- **📊 Performance Evaluation**: Comprehensive benchmarking and metrics
- **🎮 Interactive Demo**: User-friendly Gradio interface
- **🐍 Multiple Interfaces**: CLI, web demo, interactive Python session

## 🏗️ Architecture

```
User Query → Task Planner → Tool Router → Tool Execution → Response Synthesis
                 ↓              ↓
           Memory Module ← Result Storage
```

### Core Components

1. **MultiToolLLMAgent**: Main orchestrator that manages the entire workflow
2. **Task Planner**: Decomposes complex queries into executable subgoals
3. **Tool Router**: Intelligently selects appropriate tools for each subtask
4. **Memory Module**: Manages both short-term and long-term interaction history
5. **Tool Ecosystem**: Extensible set of specialized tools
6. **Evaluation Suite**: Comprehensive performance assessment framework

## 🛠️ Available Tools

| Tool | Description | Use Cases |
|------|-------------|-----------|
| **Web Search** | Search the internet using DuckDuckGo API | Current events, research, fact-checking |
| **Calculator** | Safe mathematical expression evaluation | Calculations, financial analysis, statistics |
| **Code Executor** | Python code execution in isolated environment | Data processing, algorithms, automation |
| **Document Summarizer** | Text and URL content summarization | Content analysis, research synthesis |

## 🚀 Quick Start

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/multi-tool-llm-agent.git
cd multi-tool-llm-agent
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:
```bash
OPENAI_API_KEY=your_openai_api_key_here
# OR
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Optional configurations
LLM_PROVIDER=openai  # or anthropic
MODEL_NAME=gpt-4     # or claude-3-sonnet-20240229
MAX_RETRIES=3
DEBUG=false
```

### Running the Agent

#### 🎮 Demo Mode (Recommended)
Launch the interactive Gradio web interface:
```bash
python main.py --mode demo
```
Visit `http://localhost:7860` in your browser.

#### 💬 CLI Mode
Use the command-line interface:
```bash
python main.py --mode cli
```

#### 📊 Evaluation Mode
Run performance benchmarks:
```bash
python main.py --mode evaluate
```

#### 🐍 Interactive Mode
Python REPL with agent loaded:
```bash
python main.py --mode interactive
```

## 📋 Usage Examples

### Research + Calculation
```
Query: "What's the population of Tokyo and what percentage does that represent of Japan's total population?"

Agent Response:
1. 🔍 Searches for Tokyo population data
2. 🔍 Searches for Japan total population  
3. 🧮 Calculates the percentage
4. 📝 Synthesizes comprehensive answer
```

### Code Generation + Execution
```
Query: "Write Python code to generate the first 20 Fibonacci numbers and calculate their sum"

Agent Response:
1. 💻 Generates Fibonacci sequence code
2. 💻 Executes the code safely
3. 🧮 Calculates the sum of results
4. 📊 Provides detailed explanation
```

### Multi-Step Analysis
```
Query: "Research renewable energy trends, summarize key findings, and calculate potential CO2 reduction from 25% solar adoption increase"

Agent Response:
1. 🔍 Web search for renewable energy data
2. 📄 Summarizes relevant articles
3. 🧮 Performs environmental impact calculations
4. 📊 Synthesizes comprehensive analysis
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM service provider (openai/anthropic) | openai |
| `MODEL_NAME` | Model to use | gpt-4 |
| `OPENAI_API_KEY` | OpenAI API key | - |
| `ANTHROPIC_API_KEY` | Anthropic API key | - |
| `MAX_RETRIES` | Maximum retry attempts | 3 |
| `TIMEOUT` | Request timeout in seconds | 30 |
| `DEBUG` | Enable debug logging | false |

### Custom Tool Development

Create custom tools by extending the `BaseTool` class:

```python
from tools import BaseTool

class CustomTool(BaseTool):
    @property
    def name(self) -> str:
        return "custom_tool"
    
    @property 
    def description(self) -> str:
        return "Description of what this tool does"
    
    def execute(self, **kwargs):
        # Tool implementation
        return {"result": "tool output"}

# Register the tool
tools = get_default_tools()
tools["custom_tool"] = CustomTool()
```

## 📊 Evaluation Framework

The agent includes a comprehensive evaluation suite that measures:

- **Task Success Rate**: Percentage of successfully completed tasks
- **Tool Selection Accuracy**: How well the agent chooses appropriate tools
- **Response Quality**: Coherence and relevance of generated responses
- **Execution Efficiency**: Time and resource usage optimization

### Benchmark Queries

1. **Simple Math**: Basic calculations
2. **Research + Calculation**: Multi-step data gathering and processing
3. **Code Generation**: Programming task completion
4. **Multi-Modal Analysis**: Complex queries requiring multiple tools
5. **Advanced Technical**: Specialized domain tasks

Run evaluations:
```bash
python main.py --mode evaluate
```

Results include:
- Overall performance metrics
- Individual query breakdowns
- Tool usage analysis
- Error analysis and recommendations

## 🎛️ API Reference

### Core Agent Methods

```python
# Initialize agent
agent = MultiToolLLMAgent(llm_client, tools, max_retries=3)

# Execute a task
result = await agent.execute_task("Your query here")

# Check memory status
memory_summary = agent.get_memory_summary()

# Access execution history
history = agent.long_term_memory
```

### Tool Integration

```python
# Get default tools
tools = get_default_tools()

# Execute tool directly
search_tool = tools["web_search"]
result = search_tool.execute(query="Python programming")
```

## 🔍 Monitoring and Debugging

### Logging

The agent provides detailed logging at multiple levels:
- Task planning and decomposition
- Tool selection rationale
- Execution results and errors
- Memory operations
- Performance metrics

Enable debug mode:
```bash
python main.py --mode demo --debug
```

### Memory Inspection

Monitor agent memory state:
```python
memory_summary = agent.get_memory_summary()
print(f"Short-term: {memory_summary['short_term_items']} items")
print(f"Long-term: {memory_summary['long_term_items']} items") 
print(f"Success rate: {memory_summary['successful_tasks']}/{memory_summary['total_tasks']}")
```

## 🧪 Testing

Run the test suite:
```bash
pytest tests/ -v
```

Run specific test categories:
```bash
pytest tests/test_agent.py -v          # Agent tests
pytest tests/test_tools.py -v          # Tool tests  
pytest tests/test_evaluation.py -v     # Evaluation tests
```

## 🚀 Deployment

### Docker Deployment
