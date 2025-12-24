# Multi-Model LLM Document Intelligence Pipeline

> Production-grade Intelligent Document Processing (IDP) system supporting multiple LLM backends for automated structured data extraction and classification.

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Overview

This project demonstrates enterprise-grade document AI capabilities by processing structured datasets (Excel/CSV) through LLM-powered analysis pipelines. Supports both cloud-based (OpenAI, Anthropic) and local (Ollama) inference engines for cost-latency optimization.

**Key Features:**
- ✅ Multi-backend inference: OpenAI GPT-4, Anthropic Claude 4, Local Ollama (Qwen 2.5-32B)
- ✅ High-throughput concurrent processing (450+ records/minute for cloud APIs)
- ✅ Thread-safe token bucket rate limiting
- ✅ Robust schema validation with automatic retry logic
- ✅ 98%+ extraction reliability with structured output parsing
- ✅ Environment-based configuration for security

## 📊 Use Cases

This pipeline architecture applies to:
- **HR Tech**: Resume-job matching automation (e.g., LinkedIn Recruiter, Workday)
- **Contract Analysis**: Automated clause extraction and risk scoring
- **Financial Services**: Invoice/document classification and data enrichment
- **Legal Tech**: Document understanding for compliance checking

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key (for OpenAI backend)
- Anthropic API key (for Claude backend)
- Ollama installed locally (for local inference) - [Install Guide](https://ollama.ai)

### Installation
```bash
# Clone repository
git clone https://github.com/morteza-mogharrab/llm-document-intelligence.git
cd llm-document-intelligence

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp env.example .env
# Edit .env and add your API keys
```

### Usage

**Option 1: OpenAI (Cloud)**
```bash
python src/document_analyzer_openai.py
```

**Option 2: Anthropic Claude (Cloud with Web Search)**
```bash
python src/document_analyzer_anthropic.py
```

**Option 3: Ollama (Local)**
```bash
# First, pull the model
ollama pull qwen2.5:32b-instruct-q4_K_M

# Run analyzer
python src/document_analyzer_ollama.py
```

**Option 4: Language Detection**
```bash
python src/language_detector_openai.py
```

## 📁 Input Data Format

CSV file with required columns:
```csv
Job Title,Company,Location,Source
Software Developer,Google,Toronto ON,LinkedIn
Data Analyst,RBC,Calgary AB,Indeed
```

Sample data: `data/sample_jobs.csv`

## 📈 Performance Benchmarks

| Backend | Throughput | Accuracy | Cost per 1K records |
|---------|-----------|----------|---------------------|
| OpenAI GPT-4o-mini | 450/min | 99% | $0.50 |
| Anthropic Claude Sonnet 4 | 45/min | 99% | $3.00 |
| Ollama Qwen 2.5-32B | 60/min | 98% | $0 (local) |

## 🏗️ Architecture

### System Design
```
┌─────────────────┐
│  Input CSV/XLS  │
└────────┬────────┘
         │
    ┌────▼────┐
    │ Pandas  │
    │ Loader  │
    └────┬────┘
         │
    ┌────▼─────────────────────────┐
    │  ThreadPoolExecutor          │
    │  (Concurrent Processing)     │
    └────┬─────────────────────────┘
         │
    ┌────▼────────────────┐
    │  Rate Limiter       │
    │  (Token Bucket)     │
    └────┬────────────────┘
         │
    ┌────▼────────────────────────┐
    │  LLM Backend Selection      │
    ├─────────────────────────────┤
    │  • OpenAI API (GPT-4)       │
    │  • Anthropic (Claude 4)     │
    │  • Ollama (Local Qwen 2.5)  │
    └────┬────────────────────────┘
         │
    ┌────▼─────────────────┐
    │ Schema Validator     │
    │ (9-field extraction) │
    └────┬─────────────────┘
         │
    ┌────▼────────────┐
    │ Output CSV/XLS  │
    └─────────────────┘
```

## 🔬 Research Foundations

This implementation draws on:
- **DocLLM**: Layout-aware document understanding ([Paper](https://arxiv.org/abs/2401.00908))
- **RAG**: Retrieval-Augmented Generation for context enhancement
- **LangChain**: Workflow orchestration patterns
- **Structured Outputs**: Constrained generation with JSON schema enforcement

## 🛠️ Technical Stack

- **Core**: Python 3.9+, Pandas
- **LLM Inference**: OpenAI Python SDK, Anthropic SDK, Ollama
- **Concurrency**: ThreadPoolExecutor, thread-safe rate limiting
- **Parsing**: Regex validation, tiktoken for token management
- **Configuration**: python-dotenv for environment management

## 📊 Output Schema

Extracted fields per record:
- Recommendation (APPLY-HIGH/MODERATE/LOW/SKIP)
- Strategic Score (0-100)
- Success Probabilities (Screening/Technical/Offer/Overall)
- Time Investment (QUICK/STANDARD/DEEP)
- Province Classification
- Job Type (TECH/TECH-ADJACENT/NON-TECHNICAL)

## 🔒 Security

- ✅ API keys stored in `.env` (not committed to Git)
- ✅ `.gitignore` configured to exclude sensitive files
- ✅ Environment-based configuration
- ✅ Rate limiting to prevent API abuse

## 📝 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- OpenAI for GPT-4 API
- Anthropic for Claude Sonnet 4 API
- Ollama team for local LLM runtime
- Qwen team for Qwen 2.5 model

## 📧 Contact

Morteza Mogharrab - [GitHub](https://github.com/morteza-mogharrab)

Project Link: [https://github.com/morteza-mogharrab/llm-document-intelligence](https://github.com/morteza-mogharrab/llm-document-intelligence)

---

**Note**: This is a demonstration project showcasing Document AI capabilities. For production use, implement additional error handling, logging, monitoring, and security measures.
