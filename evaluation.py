import asyncio
import re
import time
import json
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from datetime import datetime
import logging

@dataclass
class EvaluationResult:
    """Data class for evaluation results"""
    query: str
    expected_tools: List[str]
    actual_tools: List[str]
    success: bool
    response_quality: float
    task_completion: float
    tool_selection_accuracy: float
    execution_time: float
    errors: List[str]
    response: str

class AgentEvaluator:
    """Comprehensive evaluation suite for the multi-tool LLM agent"""
    
    def __init__(self, agent):
        """
        Initialize evaluator with agent instance
        
        Args:
            agent: The MultiToolLLMAgent instance to evaluate
        """
        self.agent = agent
        self.logger = logging.getLogger(__name__)
        
    def get_benchmark_queries(self) -> List[Dict[str, Any]]:
        """Get standardized benchmark queries for evaluation"""
        return [
            {
                "id": 1,
                "query": "What is the current population of Tokyo and calculate what percentage that represents of Japan's total population?",
                "expected_tools": ["web_search", "calculator"],
                "expected_outcome": "Should find Tokyo and Japan population data and perform percentage calculation",
                "complexity": "medium",
                "category": "research_and_calculation"
            },
            {
                "id": 2,
                "query": "Write Python code to generate the first 20 Fibonacci numbers and then find their sum",
                "expected_tools": ["code_executor", "calculator"],
                "expected_outcome": "Should generate working Fibonacci code and calculate the sum",
                "complexity": "medium",
                "category": "programming_and_math"
            },
            {
                "id": 3,
                "query": "Find information about renewable energy trends in 2024, summarize a relevant article, and calculate the potential CO2 reduction if solar adoption increased by 25%",
                "expected_tools": ["web_search", "document_summarizer", "calculator"],
                "expected_outcome": "Should search for renewable energy info, summarize content, and perform environmental calculations",
                "complexity": "high",
                "category": "multi_step_research"
            },
            {
                "id": 4,
                "query": "What's 15% of 2,847 plus the square root of 144?",
                "expected_tools": ["calculator"],
                "expected_outcome": "Should perform mathematical calculations accurately",
                "complexity": "low",
                "category": "simple_math"
            },
            {
                "id": 5,
                "query": "Research the latest developments in quantum computing, create a Python script to simulate a simple quantum gate operation, and calculate the probability amplitudes",
                "expected_tools": ["web_search", "code_executor", "calculator"],
                "expected_outcome": "Should research quantum computing, write simulation code, and perform quantum probability calculations",
                "complexity": "high",
                "category": "advanced_technical"
            }
        ]
    
    async def run_full_evaluation(self) -> Dict[str, Any]:
        """Run complete evaluation suite"""
        self.logger.info("Starting full agent evaluation")
        start_time = time.time()
        
        benchmark_queries = self.get_benchmark_queries()
        results = []
        
        for query_data in benchmark_queries:
            self.logger.info(f"Evaluating query {query_data['id']}: {query_data['query'][:50]}...")
            result = await self.evaluate_single_query(query_data)
            results.append(result)
            
            # Brief pause between queries
            await asyncio.sleep(0.5)
        
        total_time = time.time() - start_time
        
        # Calculate overall metrics
        overall_metrics = self.calculate_overall_metrics(results)
        
        evaluation_report = {
            "timestamp": datetime.now().isoformat(),
            "total_queries": len(benchmark_queries),
            "total_time": total_time,
            "overall_metrics": overall_metrics,
            "individual_results": results,
            "summary": self.generate_evaluation_summary(results, overall_metrics)
        }
        
        self.logger.info(f"Evaluation completed in {total_time:.2f} seconds")
        return evaluation_report
    
    async def evaluate_single_query(self, query_data: Dict[str, Any]) -> EvaluationResult:
        """Evaluate agent performance on a single query"""
        query = query_data["query"]
        expected_tools = query_data["expected_tools"]
        
        try:
            # Execute the query
            start_time = time.time()
            execution_result = await self.agent.execute_task(query)
            execution_time = time.time() - start_time
            
            # Extract actual tools used
            actual_tools = execution_result.get("tools_used", [])
            success = execution_result.get("success", False)
            response = execution_result.get("response", "")
            errors = []
            
            if not success:
                errors.append(execution_result.get("error", "Unknown error"))
            
            # Calculate metrics
            tool_selection_accuracy = self.calculate_tool_selection_accuracy(expected_tools, actual_tools)
            response_quality = self.evaluate_response_quality(response, query_data)
            task_completion = self.evaluate_task_completion(execution_result, query_data)
            
            return EvaluationResult(
                query=query,
                expected_tools=expected_tools,
                actual_tools=actual_tools,
                success=success,
                response_quality=response_quality,
                task_completion=task_completion,
                tool_selection_accuracy=tool_selection_accuracy,
                execution_time=execution_time,
                errors=errors,
                response=response
            )
            
        except Exception as e:
            self.logger.error(f"Evaluation failed for query: {query[:50]}... Error: {e}")
            return EvaluationResult(
                query=query,
                expected_tools=expected_tools,
                actual_tools=[],
                success=False,
                response_quality=0.0,
                task_completion=0.0,
                tool_selection_accuracy=0.0,
                execution_time=0.0,
                errors=[str(e)],
                response=""
            )
    
    def calculate_tool_selection_accuracy(self, expected: List[str], actual: List[str]) -> float:
        """Calculate accuracy of tool selection"""
        if not expected:
            return 1.0 if not actual else 0.5
        
        expected_set = set(expected)
        actual_set = set(actual)
        
        # Calculate precision and recall
        if not actual_set:
            return 0.0
        
        intersection = expected_set.intersection(actual_set)
        precision = len(intersection) / len(actual_set)
        recall = len(intersection) / len(expected_set)
        
        # F1 score
        if precision + recall == 0:
            return 0.0
        
        f1_score = 2 * (precision * recall) / (precision + recall)
        return f1_score
    
    def evaluate_response_quality(self, response: str, query_data: Dict[str, Any]) -> float:
        """Evaluate the quality of the response"""
        if not response:
            return 0.0
        
        score = 0.0
        
        # Length check (should be substantial but not too verbose)
        if 50 <= len(response) <= 1000:
            score += 0.2
        elif len(response) > 20:
            score += 0.1
        
        # Relevance keywords check
        query_words = set(query_data["query"].lower().split())
        response_words = set(response.lower().split())
        
        # Remove stop words for better matching
        stop_words = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with", "by"}
        query_words -= stop_words
        response_words -= stop_words
        
        if query_words:
            relevance_score = len(query_words.intersection(response_words)) / len(query_words)
            score += relevance_score * 0.3
        
        # Check for numerical results (if calculation expected)
        if "calculator" in query_data["expected_tools"]:
            if re.search(r'\b\d+\.?\d*\b', response):
                score += 0.2
        
        # Check for code presence (if code execution expected)
        if "code_executor" in query_data["expected_tools"]:
            if any(keyword in response.lower() for keyword in ["code", "python", "function", "def", "import"]):
                score += 0.2
        
        # Coherence check (basic)
        sentences = response.split('.')
        if len(sentences) >= 2:
            score += 0.1
        
        return min(score, 1.0)
    
    def evaluate_task_completion(self, execution_result: Dict[str, Any], query_data: Dict[str, Any]) -> float:
        """Evaluate how well the task was completed"""
        if not execution_result.get("success", False):
            return 0.0
        
        score = 0.5  # Base score for successful execution
        
        # Check if all expected tools were used
        expected_tools = set(query_data["expected_tools"])
        actual_tools = set(execution_result.get("tools_used", []))
        
        if expected_tools.issubset(actual_tools):
            score += 0.3
        else:
            # Partial credit for using some expected tools
            overlap = len(expected_tools.intersection(actual_tools))
            score += 0.3 * (overlap / len(expected_tools)) if expected_tools else 0
        
        # Check subgoal results
        subgoal_results = execution_result.get("subgoal_results", [])
        if subgoal_results:
            success_rate = sum(1 for r in subgoal_results if r.success) / len(subgoal_results)
            score += 0.2 * success_rate
        
        return min(score, 1.0)
    
    def calculate_overall_metrics(self, results: List[EvaluationResult]) -> Dict[str, float]:
        """Calculate overall performance metrics"""
        if not results:
            return {}
        
        total_queries = len(results)
        successful_queries = sum(1 for r in results if r.success)
        
        avg_tool_accuracy = sum(r.tool_selection_accuracy for r in results) / total_queries
        avg_response_quality = sum(r.response_quality for r in results) / total_queries
        avg_task_completion = sum(r.task_completion for r in results) / total_queries
        avg_execution_time = sum(r.execution_time for r in results) / total_queries
        
        success_rate = successful_queries / total_queries
        
        # Calculate complexity-based metrics
        complexity_performance = {}
        for result in results:
            # Find original query data for complexity
            complexity = "medium"  # Default
            for q in self.get_benchmark_queries():
                if q["query"] == result.query:
                    complexity = q["complexity"]
                    break
            
            if complexity not in complexity_performance:
                complexity_performance[complexity] = []
            complexity_performance[complexity].append(result.task_completion)
        
        # Average performance by complexity
        for complexity in complexity_performance:
            scores = complexity_performance[complexity]
            complexity_performance[complexity] = sum(scores) / len(scores)
        
        return {
            "success_rate": success_rate,
            "avg_tool_selection_accuracy": avg_tool_accuracy,
            "avg_response_quality": avg_response_quality,
            "avg_task_completion": avg_task_completion,
            "avg_execution_time": avg_execution_time,
            "complexity_performance": complexity_performance,
            "total_errors": sum(len(r.errors) for r in results)
        }
    
    def generate_evaluation_summary(self, results: List[EvaluationResult], metrics: Dict[str, float]) -> str:
        """Generate human-readable evaluation summary"""
        summary_lines = [
            f"Agent Evaluation Summary",
            f"=" * 50,
            f"Overall Success Rate: {metrics['success_rate']:.1%}",
            f"Tool Selection Accuracy: {metrics['avg_tool_selection_accuracy']:.1%}",
            f"Response Quality: {metrics['avg_response_quality']:.1%}",
            f"Task Completion: {metrics['avg_task_completion']:.1%}",
            f"Average Execution Time: {metrics['avg_execution_time']:.2f}s",
            f"",
            f"Performance by Complexity:",
        ]
        
        for complexity, score in metrics.get("complexity_performance", {}).items():
            summary_lines.append(f"  {complexity.title()}: {score:.1%}")
        
        summary_lines.extend([
            f"",
            f"Individual Query Results:",
        ])
        
        for i, result in enumerate(results, 1):
            status = "✓" if result.success else "✗"
            summary_lines.append(
                f"  {i}. {status} Tools: {result.actual_tools} "
                f"(Completion: {result.task_completion:.1%})"
            )
        
        if metrics.get("total_errors", 0) > 0:
            summary_lines.extend([
                f"",
                f"Errors Encountered: {metrics['total_errors']}",
            ])
            
            for result in results:
                if result.errors:
                    summary_lines.append(f"  Query: {result.query[:50]}...")
                    for error in result.errors:
                        summary_lines.append(f"    Error: {error}")
        
        return "\n".join(summary_lines)
    
    def save_evaluation_report(self, report: Dict[str, Any], filename: str = None):
        """Save evaluation report to JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"agent_evaluation_{timestamp}.json"
        
        # Convert EvaluationResult objects to dicts for JSON serialization
        serializable_report = report.copy()
        serializable_results = []
        
        for result in report["individual_results"]:
            if isinstance(result, EvaluationResult):
                result_dict = {
                    "query": result.query,
                    "expected_tools": result.expected_tools,
                    "actual_tools": result.actual_tools,
                    "success": result.success,
                    "response_quality": result.response_quality,
                    "task_completion": result.task_completion,
                    "tool_selection_accuracy": result.tool_selection_accuracy,
                    "execution_time": result.execution_time,
                    "errors": result.errors,
                    "response": result.response
                }
                serializable_results.append(result_dict)
            else:
                serializable_results.append(result)
        
        serializable_report["individual_results"] = serializable_results
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(serializable_report, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Evaluation report saved to {filename}")
            return filename
            
        except Exception as e:
            self.logger.error(f"Failed to save evaluation report: {e}")
            return None

# Example usage
async def run_evaluation_example(agent):
    """Example of how to run the evaluation suite"""
    evaluator = AgentEvaluator(agent)
    
    print("Running agent evaluation suite...")
    report = await evaluator.run_full_evaluation()
    
    print("\n" + report["summary"])
    
    # Save detailed report
    filename = evaluator.save_evaluation_report(report)
    if filename:
        print(f"\nDetailed report saved to: {filename}")
    
    return report