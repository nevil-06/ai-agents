import json
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import asyncio
import re

@dataclass
class TaskResult:
    """Data class for task execution results"""
    success: bool
    result: Any
    tool_used: str
    error_message: Optional[str] = None
    execution_time: Optional[float] = None

@dataclass
class MemoryItem:
    """Data class for memory items"""
    timestamp: datetime
    task: str
    result: str
    tools_used: List[str]
    success: bool

class MultiToolLLMAgent:
    """
    A multi-tool LLM agent that can interpret complex tasks,
    select appropriate tools, and execute them autonomously.
    """
    
    def __init__(self, llm_client, tools: Dict, max_retries: int = 3):
        """
        Initialize the agent with LLM client and available tools
        
        Args:
            llm_client: LLM client (OpenAI, Claude, etc.)
            tools: Dictionary of available tools
            max_retries: Maximum retry attempts for failed tasks
        """
        self.llm_client = llm_client
        self.tools = tools
        self.max_retries = max_retries
        
        # Memory components
        self.short_term_memory: List[MemoryItem] = []
        self.long_term_memory: List[MemoryItem] = []
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def get_system_prompt(self) -> str:
        """Generate system prompt for the LLM"""
        available_tools = ", ".join(self.tools.keys())
        
        return f"""
You are an autonomous AI agent with access to multiple tools. Your job is to:
1. Analyze user tasks and break them into subgoals
2. Select appropriate tools for each subgoal
3. Execute tasks step by step
4. Synthesize results into coherent responses

Available tools: {available_tools}

IMPORTANT GUIDELINES:
- Always think step by step
- Break complex tasks into smaller subgoals
- Choose the most appropriate tool for each subtask
- If a tool fails, try an alternative approach
- Reference previous interactions when relevant
- Provide clear, coherent responses

Tool Usage Format:
Use this exact format when calling tools:
TOOL_CALL: tool_name
PARAMETERS: {{"param1": "value1", "param2": "value2"}}

Task Planning Format:
PLAN:
1. Subgoal 1 - Tool: tool_name
2. Subgoal 2 - Tool: tool_name
3. ...

Memory Reference Format:
MEMORY_SEARCH: relevant keywords
"""

    async def plan_task(self, user_input: str) -> List[Dict[str, Any]]:
        """
        Break down user input into executable subgoals
        
        Args:
            user_input: Natural language task description
            
        Returns:
            List of subgoals with tool assignments
        """
        memory_context = self._get_relevant_memory(user_input)
        
        planning_prompt = f"""
Current task: {user_input}

Relevant past interactions:
{memory_context}

Create a step-by-step plan to complete this task. Consider:
- What information do you need?
- What calculations are required?
- What tools would be most effective?
- How do the steps build on each other?

Provide your plan in the specified format.
"""

        try:
            response = await self._call_llm(planning_prompt)
            return self._parse_plan(response)
            # response = await self.llm_client.chat(messages, temperature=0.1)
            # return response
        except Exception as e:
            self.logger.error(f"Planning failed: {e}")
            return [{"subgoal": user_input, "tool": "web_search", "params": {"query": user_input}}]

    async def execute_task(self, user_input: str) -> Dict[str, Any]:
        """
        Main execution method for processing user tasks
        
        Args:
            user_input: User's natural language request
            
        Returns:
            Execution result with details
        """
        start_time = datetime.now()
        
        try:
            # Plan the task
            subgoals = await self.plan_task(user_input)
            self.logger.info(f"Generated {len(subgoals)} subgoals")
            
            # Execute each subgoal
            results = []
            for i, subgoal in enumerate(subgoals):
                self.logger.info(f"Executing subgoal {i+1}: {subgoal['subgoal']}")
                result = await self._execute_subgoal(subgoal)
                results.append(result)
                
                # If critical subgoal fails, attempt retry or replanning
                if not result.success and subgoal.get('critical', False):
                    await self._handle_failure(subgoal, result)
            
            # Synthesize final response
            final_response = await self._synthesize_response(user_input, results)
            
            # Store in memory
            self._store_memory(user_input, final_response, results)
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return {
                "success": True,
                "response": final_response,
                "subgoal_results": results,
                "execution_time": execution_time,
                "tools_used": [r.tool_used for r in results]
            }
            
        except Exception as e:
            self.logger.error(f"Task execution failed: {e}")
            return {
                "success": False,
                "response": f"I encountered an error while processing your request: {str(e)}",
                "error": str(e)
            }

    async def _execute_subgoal(self, subgoal: Dict[str, Any]) -> TaskResult:
        """Execute a single subgoal with retry logic"""
        tool_name = subgoal.get('tool')
        params = subgoal.get('params', {})
        
        for attempt in range(self.max_retries):
            try:
                if tool_name not in self.tools:
                    return TaskResult(False, None, tool_name, f"Tool '{tool_name}' not available")
                
                tool = self.tools[tool_name]
                start_time = datetime.now()
                
                # Execute the tool
                if asyncio.iscoroutinefunction(tool.execute):
                    result = await tool.execute(**params)
                else:
                    result = tool.execute(**params)
                
                execution_time = (datetime.now() - start_time).total_seconds()
                
                return TaskResult(True, result, tool_name, None, execution_time)
                
            except Exception as e:
                self.logger.warning(f"Attempt {attempt + 1} failed for {tool_name}: {e}")
                if attempt == self.max_retries - 1:
                    return TaskResult(False, None, tool_name, str(e))
                
                # Wait before retry
                await asyncio.sleep(0.5 * (attempt + 1))
        
        return TaskResult(False, None, tool_name, "Max retries exceeded")

    async def _synthesize_response(self, user_input: str, results: List[TaskResult]) -> str:
        """Synthesize subgoal results into coherent response"""
        results_summary = []
        for i, result in enumerate(results):
            if result.success:
                results_summary.append(f"Step {i+1} ({result.tool_used}): {result.result}")
            else:
                results_summary.append(f"Step {i+1} ({result.tool_used}): Failed - {result.error_message}")
        
        synthesis_prompt = f"""
Original task: {user_input}

Execution results:
{chr(10).join(results_summary)}

Synthesize these results into a clear, helpful response for the user. 
- Combine information from successful steps
- Address any failures appropriately
- Provide a complete answer to the original question
- Be concise but comprehensive
"""
        
        try:
            return await self._call_llm(synthesis_prompt)
        except Exception as e:
            self.logger.error(f"Response synthesis failed: {e}")
            return "I gathered some information but had trouble synthesizing a complete response."

    def _parse_plan(self, plan_text: str) -> List[Dict[str, Any]]:
        """Parse LLM planning output into structured subgoals"""
        subgoals = []
        
        # Look for numbered steps in the plan
        plan_pattern = r'(\d+)\.\s*(.+?)\s*-\s*Tool:\s*(\w+)'
        matches = re.findall(plan_pattern, plan_text, re.IGNORECASE)
        
        for match in matches:
            step_num, description, tool = match
            subgoals.append({
                "step": int(step_num),
                "subgoal": description.strip(),
                "tool": tool.lower(),
                "params": self._infer_tool_params(description, tool)
            })
        
        # Fallback if no structured plan found
        if not subgoals:
            subgoals.append({
                "step": 1,
                "subgoal": "Process user request",
                "tool": "web_search",
                "params": {"query": plan_text[:100]}
            })
        
        return subgoals

    def _infer_tool_params(self, description: str, tool: str) -> Dict[str, Any]:
        """Infer tool parameters from description"""
        params = {}
        
        if tool == "web_search":
            params["query"] = description
        elif tool == "calculator":
            # Extract mathematical expressions
            math_pattern = r'[\d+\-*/().\s]+'
            match = re.search(math_pattern, description)
            params["expression"] = match.group() if match else description
        elif tool == "code_executor":
            params["code"] = f"# {description}\nprint('Processing: {description}')"
        elif tool == "document_summarizer":
            # Look for URLs in description
            url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
            match = re.search(url_pattern, description)
            if match:
                params["url"] = match.group()
            else:
                params["text"] = description
        
        return params

    def _get_relevant_memory(self, query: str, max_items: int = 3) -> str:
        """Retrieve relevant past interactions"""
        if not self.long_term_memory:
            return "No previous interactions."
        
        # Simple relevance scoring based on keyword overlap
        query_words = set(query.lower().split())
        memory_scores = []
        
        for memory in self.long_term_memory[-10:]:  # Last 10 items
            memory_words = set(memory.task.lower().split())
            score = len(query_words.intersection(memory_words))
            if score > 0:
                memory_scores.append((score, memory))
        
        # Sort by relevance and take top items
        memory_scores.sort(key=lambda x: x[0], reverse=True)
        relevant_memories = [mem for _, mem in memory_scores[:max_items]]
        
        if not relevant_memories:
            return "No directly relevant previous interactions."
        
        context = []
        for mem in relevant_memories:
            context.append(f"Previous task: {mem.task} -> Result: {mem.result[:100]}...")
        
        return "\n".join(context)

    def _store_memory(self, task: str, result: str, subgoal_results: List[TaskResult]):
        """Store interaction in both short and long-term memory"""
        memory_item = MemoryItem(
            timestamp=datetime.now(),
            task=task,
            result=result,
            tools_used=[r.tool_used for r in subgoal_results],
            success=all(r.success for r in subgoal_results)
        )
        
        self.short_term_memory.append(memory_item)
        self.long_term_memory.append(memory_item)
        
        # Keep short-term memory manageable
        if len(self.short_term_memory) > 10:
            self.short_term_memory.pop(0)
        
        # Keep long-term memory manageable (in production, use proper storage)
        if len(self.long_term_memory) > 100:
            self.long_term_memory.pop(0)

    async def _handle_failure(self, failed_subgoal: Dict[str, Any], result: TaskResult):
        """Handle subgoal failures with retry or replanning"""
        self.logger.warning(f"Critical subgoal failed: {failed_subgoal['subgoal']}")
        
        # Try alternative tool if available
        alternative_tools = self._get_alternative_tools(failed_subgoal['tool'])
        
        for alt_tool in alternative_tools:
            self.logger.info(f"Trying alternative tool: {alt_tool}")
            alt_subgoal = failed_subgoal.copy()
            alt_subgoal['tool'] = alt_tool
            
            alt_result = await self._execute_subgoal(alt_subgoal)
            if alt_result.success:
                self.logger.info(f"Alternative tool {alt_tool} succeeded")
                return alt_result
        
        self.logger.warning("No alternative tools succeeded")
        return result

    def _get_alternative_tools(self, failed_tool: str) -> List[str]:
        """Get alternative tools for common use cases"""
        alternatives = {
            "web_search": ["document_summarizer"],
            "calculator": ["code_executor"],
            "code_executor": ["calculator"],
            "document_summarizer": ["web_search"]
        }
        
        return alternatives.get(failed_tool, [])

    async def _call_llm(self, prompt: str) -> str:
        """Call the LLM with system prompt and user prompt"""
        try:
            # This is a generic interface - adapt based on your LLM client
            messages = [
                {"role": "system", "content": self.get_system_prompt()},
                {"role": "user", "content": prompt}
            ]
            
            # Adapt this based on your LLM client (OpenAI, Claude, etc.)
            response = await self.llm_client.chat.completions.create(
                model="gpt-4",
                messages=messages,
                temperature=0.1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            raise

    def get_memory_summary(self) -> Dict[str, Any]:
        """Get summary of agent's memory state"""
        return {
            "short_term_items": len(self.short_term_memory),
            "long_term_items": len(self.long_term_memory),
            "recent_tasks": [mem.task for mem in self.short_term_memory[-3:]],
            "successful_tasks": sum(1 for mem in self.long_term_memory if mem.success),
            "total_tasks": len(self.long_term_memory)
        }