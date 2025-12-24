"""
LLM Document Intelligence Pipeline

A production-grade Intelligent Document Processing (IDP) system supporting
multiple LLM backends for automated structured data extraction and classification.

Supported backends:
- OpenAI (GPT-4o-mini)
- Anthropic (Claude Sonnet 4 with web search)
- Ollama (Local inference with Qwen 2.5)

Author: Morteza Mogharrab
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Morteza Mogharrab"

# Import main analyzer classes for convenient access
try:
    from .document_analyzer_openai import DocumentAnalyzer as OpenAIAnalyzer
except ImportError:
    OpenAIAnalyzer = None

try:
    from .document_analyzer_ollama import DocumentAnalyzer as OllamaAnalyzer
except ImportError:
    OllamaAnalyzer = None

try:
    from .document_analyzer_anthropic import JobAnalyzer as AnthropicAnalyzer
except ImportError:
    AnthropicAnalyzer = None

try:
    from .language_detector_openai import LanguageDetector
except ImportError:
    LanguageDetector = None

# Import utilities
from .utils.rate_limiter import ThreadSafeRateLimiter
from .utils.parsers import StructuredOutputParser

__all__ = [
    'OpenAIAnalyzer',
    'OllamaAnalyzer',
    'AnthropicAnalyzer',
    'LanguageDetector',
    'ThreadSafeRateLimiter',
    'StructuredOutputParser',
]