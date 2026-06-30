# 🧠 Prompt Cost Analyzer & Pattern Library

A CLI tool that estimates token usage and cost for prompts across **12 major LLM providers/models**, analyzes prompt quality with actionable suggestions, and includes a built-in library of **16 proven prompt patterns** with templates and examples.

## Features

### 📊 Token & Cost Estimation
- Estimate token count using character-based heuristic with CJK adjustment
- Calculate costs across 12 providers/models (GPT-4o, Claude, Gemini, DeepSeek, Mistral)
- Support for cached input pricing
- Task-type-aware output token estimation

### ✅ Prompt Quality Analysis
- 10-point quality check: vagueness, missing context, ambiguous pronouns, negative phrasing
- Score out of 100 with letter grade (A-F)
- Specific, actionable improvement suggestions
- Strengths identification

### 🧩 Prompt Pattern Library (16 Patterns)
| Pattern | Best For |
|---|---|
| Chain-of-Thought | Math, logic, multi-step reasoning |
| Few-Shot Learning | Classification, formatting |
| Persona/Role Prompting | Domain-specific tasks |
| Tree-of-Thoughts | Creative problem solving |
| Structured Output | Data extraction, APIs |
| Self-Consistency | Factual accuracy |
| ReAct | Agentic tool use |
| Contrastive | Safety, style control |
| Step-Back | First-principles reasoning |
| Reflection | Code review, polish |
| Jigsaw | Complex multi-part tasks |
| Emotional | Maximum effort tasks |
| Meta-Prompting | Task decomposition |
| Multi-Shot Chain | Teaching, iterative refinement |
| Constrained | Production/budget tasks |
| Socratic Questioning | Education, debugging |

### 🔄 Prompt Comparison
- Side-by-side comparison of two prompts
- Quality score, token count, and cheapest/priciest provider for each
- Auto-declares a winner

## Quick Start

```bash
# Analyze a prompt
python3 prompt-cost-analyzer.py --prompt "Summarize this text for a technical audience"

# Read from file
python3 prompt-cost-analyzer.py --file my-prompt.txt

# Compare two prompts
python3 prompt-cost-analyzer.py --compare "vague" "detailed with examples"

# List all patterns
python3 prompt-cost-analyzer.py --patterns

# Quick cheapest check
python3 prompt-cost-analyzer.py --cheapest "Explain quantum computing"

# Export as JSON
python3 prompt-cost-analyzer.py --json

# Interactive mode
python3 prompt-cost-analyzer.py --interactive
```

## Providers Covered

| Provider | Models | Input ($/1M tok) | Output ($/1M tok) |
|---|---|---|---|
| **Google** | Gemini 2.0 Flash | $0.10 | $0.40 |
| **OpenAI** | GPT-4o-mini | $0.15 | $0.60 |
| **DeepSeek** | V3 | $0.27 | $1.10 |
| **Mistral** | Small | $0.60 | $1.80 |
| **DeepSeek** | R1 | $0.55 | $2.19 |
| **Anthropic** | Claude 3.5 Haiku | $0.80 | $4.00 |
| **OpenAI** | o3-mini | $1.10 | $4.40 |
| **Google** | Gemini 2.0 Pro | $1.25 | $5.00 |
| **Mistral** | Large | $2.00 | $6.00 |
| **OpenAI** | GPT-4o | $2.50 | $10.00 |
| **Anthropic** | Claude 3.5 Sonnet | $3.00 | $15.00 |
| **OpenAI** | o1 | $15.00 | $60.00 |

## Data Output

All analysis results are exported as structured JSON to `~/.hermes/data/prompt-cost-analyzer.json`, including full provider pricing tables, pattern library, and last analysis results — ready for dashboards and downstream tools.

## License

MIT
