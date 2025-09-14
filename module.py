import requests
import json
import ast
import operator
import re
import subprocess
import tempfile
import os
from typing import Any, Dict
from abc import ABC, abstractmethod
from urllib.parse import urlparse
import logging

class BaseTool(ABC):
    """Abstract base class for all tools"""
    
    @abstractmethod
    def execute(self, **kwargs) -> Any:
        """Execute the tool with given parameters"""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Tool name identifier"""
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description for the agent"""
        pass

class WebSearchTool(BaseTool):
    """Web search tool using DuckDuckGo Instant Answer API"""
    
    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.logger = logging.getLogger(__name__)
    
    @property
    def name(self) -> str:
        return "web_search"
    
    @property
    def description(self) -> str:
        return "Search the web for information on any topic"
    
    def execute(self, query: str, **kwargs) -> Dict[str, Any]:
        """
        Execute web search
        
        Args:
            query: Search query string
            
        Returns:
            Search results with snippets and URLs
        """
        try:
            # Use DuckDuckGo Instant Answer API
            url = "https://api.duckduckgo.com/"
            params = {
                'q': query,
                'format': 'json',
                'no_redirect': '1',
                'no_html': '1',
                'skip_disambig': '1'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            
            # Get instant answer if available
            if data.get('AbstractText'):
                results.append({
                    'title': data.get('Heading', 'Instant Answer'),
                    'snippet': data.get('AbstractText'),
                    'url': data.get('AbstractURL', ''),
                    'source': 'DuckDuckGo Instant Answer'
                })
            
            # Get related topics
            for topic in data.get('RelatedTopics', [])[:self.max_results-1]:
                if isinstance(topic, dict) and topic.get('Text'):
                    results.append({
                        'title': topic.get('Text', '').split(' - ')[0],
                        'snippet': topic.get('Text', ''),
                        'url': topic.get('FirstURL', ''),
                        'source': 'Related Topic'
                    })
            
            # Fallback search using a simple scraping approach
            if not results:
                results = self._fallback_search(query)
            
            return {
                'query': query,
                'results': results,
                'total_results': len(results),
                'success': True
            }
            
        except Exception as e:
            self.logger.error(f"Web search failed: {e}")
            return {
                'query': query,
                'results': [],
                'error': str(e),
                'success': False
            }
    
    def _fallback_search(self, query: str) -> list:
        """Fallback search method when API fails"""
        # In a real implementation, you might use:
        # - Google Custom Search API
        # - Bing Search API
        # - SerpAPI
        # For demo purposes, return simulated results
        
        return [{
            'title': f"Information about {query}",
            'snippet': f"This is simulated search result for '{query}'. In a production environment, this would be replaced with actual search results from a search API.",
            'url': f"https://example.com/search?q={query}",
            'source': 'Simulated Result'
        }]

class CalculatorTool(BaseTool):
    """Mathematical calculator tool with support for complex expressions"""
    
    def __init__(self):
        # Safe mathematical operators
        self.safe_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.BitXor: operator.xor,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
            ast.Mod: operator.mod,
        }
        
        # Safe functions
        self.safe_functions = {
            'abs': abs,
            'min': min,
            'max': max,
            'round': round,
            'sum': sum,
        }
        
        self.logger = logging.getLogger(__name__)
    
    @property
    def name(self) -> str:
        return "calculator"
    
    @property
    def description(self) -> str:
        return "Perform mathematical calculations and evaluate expressions"
    
    def execute(self, expression: str, **kwargs) -> Dict[str, Any]:
        """
        Execute mathematical calculation
        
        Args:
            expression: Mathematical expression to evaluate
            
        Returns:
            Calculation result
        """
        try:
            # Clean the expression
            expression = self._clean_expression(expression)
            
            # Parse and evaluate safely
            result = self._safe_eval(expression)
            
            return {
                'expression': expression,
                'result': result,
                'success': True
            }
            
        except Exception as e:
            self.logger.error(f"Calculation failed: {e}")
            return {
                'expression': expression,
                'error': str(e),
                'success': False
            }
    
    def _clean_expression(self, expression: str) -> str:
        """Clean and prepare expression for evaluation"""
        # Remove common text that might accompany math expressions
        expression = re.sub(r'\bwhat is\b|\bcalculate\b|\bcompute\b|\bsolve\b', '', expression, flags=re.IGNORECASE)
        expression = re.sub(r'\?', '', expression)
        expression = expression.strip()
        
        # Replace common math symbols
        replacements = {
            '×': '*',
            '÷': '/',
            '^': '**',
        }
        
        for old, new in replacements.items():
            expression = expression.replace(old, new)
        
        return expression
    
    def _safe_eval(self, expression: str) -> float:
        """Safely evaluate mathematical expression"""
        try:
            # Parse the expression
            node = ast.parse(expression, mode='eval')
            return self._eval_node(node.body)
        except:
            # Fallback to simpler evaluation
            try:
                # Very basic eval with restricted builtins
                allowed_names = {"__builtins__": {}}
                return eval(expression, allowed_names)
            except:
                raise ValueError(f"Cannot evaluate expression: {expression}")
    
    def _eval_node(self, node):
        """Recursively evaluate AST nodes"""
        if isinstance(node, ast.Constant):  # Numbers
            return node.value
        elif isinstance(node, ast.BinOp):  # Binary operations
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            operator_func = self.safe_operators.get(type(node.op))
            if operator_func:
                return operator_func(left, right)
            else:
                raise ValueError(f"Unsupported operator: {type(node.op)}")
        elif isinstance(node, ast.UnaryOp):  # Unary operations
            operand = self._eval_node(node.operand)
            operator_func = self.safe_operators.get(type(node.op))
            if operator_func:
                return operator_func(operand)
            else:
                raise ValueError(f"Unsupported unary operator: {type(node.op)}")
        elif isinstance(node, ast.Call):  # Function calls
            func_name = node.func.id
            if func_name in self.safe_functions:
                args = [self._eval_node(arg) for arg in node.args]
                return self.safe_functions[func_name](*args)
            else:
                raise ValueError(f"Unsupported function: {func_name}")
        else:
            raise ValueError(f"Unsupported node type: {type(node)}")

class CodeExecutorTool(BaseTool):
    """Python code execution tool with safety restrictions"""
    
    def __init__(self, timeout: int = 10):
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        
        # Restricted imports for security
        self.allowed_imports = {
            'math', 'random', 'datetime', 'json', 're', 'collections',
            'itertools', 'functools', 'operator', 'string', 'decimal'
        }
    
    @property
    def name(self) -> str:
        return "code_executor"
    
    @property
    def description(self) -> str:
        return "Execute Python code for data processing, calculations, and analysis"
    
    def execute(self, code: str, **kwargs) -> Dict[str, Any]:
        """
        Execute Python code safely
        
        Args:
            code: Python code to execute
            
        Returns:
            Execution result with output and any errors
        """
        try:
            # Validate code for safety
            if not self._is_code_safe(code):
                return {
                    'code': code,
                    'error': 'Code contains potentially unsafe operations',
                    'success': False
                }
            
            # Execute code in isolated environment
            result = self._execute_isolated(code)
            
            return {
                'code': code,
                'output': result['output'],
                'error': result.get('error'),
                'success': result['success']
            }
            
        except Exception as e:
            self.logger.error(f"Code execution failed: {e}")
            return {
                'code': code,
                'error': str(e),
                'success': False
            }
    
    def _is_code_safe(self, code: str) -> bool:
        """Check if code is safe to execute"""
        dangerous_patterns = [
            r'\bimport\s+os\b',
            r'\bimport\s+subprocess\b',
            r'\bimport\s+sys\b',
            r'\b__import__\b',
            r'\beval\b',
            r'\bexec\b',
            r'\bopen\b',
            r'\bfile\b',
            r'\binput\b',
            r'\braw_input\b',
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, code, re.IGNORECASE):
                return False
        
        return True
    
    def _execute_isolated(self, code: str) -> Dict[str, Any]:
        """Execute code in an isolated environment"""
        try:
            # Create temporary file for code execution
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_file = f.name
            
            try:
                # Execute with subprocess for isolation
                result = subprocess.run(
                    ['python', temp_file],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout
                )
                
                return {
                    'output': result.stdout,
                    'error': result.stderr if result.stderr else None,
                    'success': result.returncode == 0
                }
                
            finally:
                # Clean up temporary file
                os.unlink(temp_file)
                
        except subprocess.TimeoutExpired:
            return {
                'output': '',
                'error': f'Code execution timed out after {self.timeout} seconds',
                'success': False
            }
        except Exception as e:
            return {
                'output': '',
                'error': str(e),
                'success': False
            }

class DocumentSummarizerTool(BaseTool):
    """Tool for summarizing documents from URLs or text"""
    
    def __init__(self, max_length: int = 500):
        self.max_length = max_length
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.logger = logging.getLogger(__name__)
    
    @property
    def name(self) -> str:
        return "document_summarizer"
    
    @property
    def description(self) -> str:
        return "Summarize documents from URLs or provided text"
    
    def execute(self, url: str = None, text: str = None, **kwargs) -> Dict[str, Any]:
        """
        Summarize document content
        
        Args:
            url: URL to fetch and summarize
            text: Direct text to summarize
            
        Returns:
            Summary of the content
        """
        try:
            content = ""
            source = ""
            
            if url:
                content = self._fetch_url_content(url)
                source = url
            elif text:
                content = text
                source = "provided text"
            else:
                return {
                    'error': 'Either url or text parameter required',
                    'success': False
                }
            
            if not content:
                return {
                    'source': source,
                    'error': 'No content to summarize',
                    'success': False
                }
            
            summary = self._summarize_text(content)
            
            return {
                'source': source,
                'original_length': len(content),
                'summary': summary,
                'summary_length': len(summary),
                'success': True
            }
            
        except Exception as e:
            self.logger.error(f"Document summarization failed: {e}")
            return {
                'source': source if 'source' in locals() else 'unknown',
                'error': str(e),
                'success': False
            }
    
    def _fetch_url_content(self, url: str) -> str:
        """Fetch content from URL"""
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            # Simple text extraction (in production, use libraries like BeautifulSoup)
            content = response.text
            
            # Remove HTML tags (basic approach)
            content = re.sub(r'<[^>]+>', '', content)
            
            # Clean up whitespace
            content = re.sub(r'\s+', ' ', content).strip()
            
            return content
            
        except Exception as e:
            self.logger.error(f"Failed to fetch URL {url}: {e}")
            return ""
    
    def _summarize_text(self, text: str) -> str:
        """Create extractive summary of text"""
        if len(text) <= self.max_length:
            return text
        
        # Simple extractive summarization
        sentences = self._split_sentences(text)
        
        if not sentences:
            return text[:self.max_length] + "..."
        
        # Score sentences based on word frequency and position
        word_freq = self._get_word_frequencies(text)
        sentence_scores = self._score_sentences(sentences, word_freq)
        
        # Select top sentences
        top_sentences = sorted(sentence_scores, key=lambda x: x[1], reverse=True)
        
        summary_sentences = []
        current_length = 0
        
        for sentence, score in top_sentences:
            if current_length + len(sentence) <= self.max_length:
                summary_sentences.append(sentence)
                current_length += len(sentence)
            else:
                break
        
        # Sort selected sentences by original order
        original_order = []
        for sentence in summary_sentences:
            original_order.append((sentences.index(sentence), sentence))
        
        original_order.sort(key=lambda x: x[0])
        summary = ' '.join([sent for _, sent in original_order])
        
        return summary if summary else text[:self.max_length] + "..."
    
    def _split_sentences(self, text: str) -> list:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    
    def _get_word_frequencies(self, text: str) -> dict:
        """Calculate word frequencies"""
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these',
            'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him',
            'her', 'us', 'them'
        }
        
        filtered_words = [word for word in words if word not in stop_words]
        
        word_freq = {}
        for word in filtered_words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        return word_freq
    
    def _score_sentences(self, sentences: list, word_freq: dict) -> list:
        """Score sentences based on word frequencies"""
        sentence_scores = []
        
        for i, sentence in enumerate(sentences):
            words = re.findall(r'\b\w+\b', sentence.lower())
            score = 0
            
            for word in words:
                score += word_freq.get(word, 0)
            
            # Normalize by sentence length
            if len(words) > 0:
                score = score / len(words)
            
            # Boost score for sentences at the beginning
            position_boost = 1.0 - (i / len(sentences)) * 0.3
            score *= position_boost
            
            sentence_scores.append((sentence, score))
        
        return sentence_scores

# Tool Registry
def get_default_tools() -> Dict[str, BaseTool]:
    """Get the default set of tools for the agent"""
    return {
        "web_search": WebSearchTool(),
        "calculator": CalculatorTool(),
        "code_executor": CodeExecutorTool(),
        "document_summarizer": DocumentSummarizerTool()
    }