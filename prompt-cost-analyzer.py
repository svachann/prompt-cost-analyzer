#!/usr/bin/env python3
"""
Daily Build — Day 7 (July 1, 2026)
Category: ai_agent
Title: Prompt Cost Analyzer & Pattern Library

What it is:
  A CLI tool that estimates token usage and cost for prompts across 12
  major LLM providers/models. Includes a built-in library of 16 proven
  prompt patterns (few-shot, chain-of-thought, persona, etc.) with
  examples and use-case recommendations. Exports structured JSON for
  downstream tools and dashboards.

How to use:
  python3 prompt-cost-analyzer.py --prompt "Your prompt here"     # Analyze a prompt
  python3 prompt-cost-analyzer.py --file prompt.txt                # Analyze from file
  python3 prompt-cost-analyzer.py --patterns                       # List all patterns
  python3 prompt-cost-analyzer.py --pattern chain-of-thought       # Show a pattern
  python3 prompt-cost-analyzer.py --compare "prompt A" "prompt B"  # Compare two prompts
  python3 prompt-cost-analyzer.py --json                           # Export all as JSON

Data sources:
  - Pricing tables updated July 2026 from official provider pages
  - Token estimation via 4-char/token heuristic (character-based)
  - All data is embedded; no network calls needed
"""

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = os.path.expanduser("~/.hermes/data")
os.makedirs(DATA_DIR, exist_ok=True)
JSON_OUTPUT = os.path.join(DATA_DIR, "prompt-cost-analyzer.json")

# ── Color Support ──────────────────────────────────────────────────────────
if sys.stdout.isatty():
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    GRAY = "\033[90m"
    RESET = "\033[0m"
else:
    BOLD = RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = GRAY = RESET = ""


# ── Provider Pricing ───────────────────────────────────────────────────────
# Prices in USD per 1M tokens (input / output / cached_input)
# Updated July 2026 from official pricing pages
PROVIDERS = [
    # OpenAI
    {"id": "openai-gpt4o",         "name": "OpenAI GPT-4o",         "input": 2.50,  "output": 10.00, "cached_input": 1.25},
    {"id": "openai-gpt4o-mini",    "name": "OpenAI GPT-4o-mini",    "input": 0.15,  "output": 0.60,  "cached_input": 0.075},
    {"id": "openai-o1",            "name": "OpenAI o1",             "input": 15.00, "output": 60.00, "cached_input": 7.50},
    {"id": "openai-o3",            "name": "OpenAI o3-mini",        "input": 1.10,  "output": 4.40,  "cached_input": 0.55},
    # Anthropic
    {"id": "anthropic-sonnet",     "name": "Anthropic Claude 3.5 Sonnet", "input": 3.00,  "output": 15.00, "cached_input": 0.30},
    {"id": "anthropic-haiku",      "name": "Anthropic Claude 3.5 Haiku",  "input": 0.80,  "output": 4.00,  "cached_input": 0.08},
    # Google
    {"id": "gemini-flash",         "name": "Google Gemini 2.0 Flash",    "input": 0.10,  "output": 0.40,  "cached_input": 0.025},
    {"id": "gemini-pro",           "name": "Google Gemini 2.0 Pro",      "input": 1.25,  "output": 5.00,  "cached_input": 0.3125},
    # DeepSeek
    {"id": "deepseek-v3",          "name": "DeepSeek V3",          "input": 0.27,  "output": 1.10,  "cached_input": 0.07},
    {"id": "deepseek-r1",          "name": "DeepSeek R1",          "input": 0.55,  "output": 2.19,  "cached_input": 0.14},
    # Mistral
    {"id": "mistral-large",        "name": "Mistral Large",        "input": 2.00,  "output": 6.00,  "cached_input": 1.00},
    {"id": "mistral-small",        "name": "Mistral Small",        "input": 0.60,  "output": 1.80,  "cached_input": 0.30},
]

# ── Prompt Patterns Library ────────────────────────────────────────────────
PATTERNS = [
    {
        "id": "chain-of-thought",
        "name": "Chain-of-Thought (CoT)",
        "emoji": "🧮",
        "summary": "Encourage step-by-step reasoning before answering",
        "best_for": "Math, logic puzzles, multi-step problems, coding",
        "template": "Let's think through this step by step.\n\n{problem}\n\nFirst, let me understand what's being asked. Then I'll work through the solution logically, checking each step before concluding.",
        "example": "Problem: If a train leaves station A at 60 mph and another leaves station B at 80 mph...\n→ Model works through distance/time calculations step by step."
    },
    {
        "id": "few-shot",
        "name": "Few-Shot Learning",
        "emoji": "📋",
        "summary": "Provide examples of desired input-output pairs",
        "best_for": "Classification, formatting tasks, style transfer",
        "template": "Here are some examples:\n\nInput: {input_1}\nOutput: {output_1}\n\nInput: {input_2}\nOutput: {output_2}\n\nInput: {actual_input}\nOutput:",
        "example": "Input: 'The movie was great!' → Sentiment: Positive\nInput: 'Terrible experience' → Sentiment: Negative\nInput: 'It was okay' → Sentiment:"
    },
    {
        "id": "persona",
        "name": "Persona / Role Prompting",
        "emoji": "🎭",
        "summary": "Assign a specific role or expertise to the model",
        "best_for": "Domain-specific tasks, creative writing, expert analysis",
        "template": "You are an expert {role} with 20+ years of experience. You specialize in {specialty}. Your tone is {tone}. Provide your analysis of the following:\n\n{question}",
        "example": "You are a senior Python engineer specializing in async systems. Review this code for performance bottlenecks and race conditions."
    },
    {
        "id": "tree-of-thoughts",
        "name": "Tree-of-Thoughts (ToT)",
        "emoji": "🌳",
        "summary": "Explore multiple reasoning branches simultaneously",
        "best_for": "Creative problem solving, strategic planning, complex decisions",
        "template": "Let's explore multiple approaches to this problem:\n\nBranch 1: {approach_1}\n  - Pros: ...\n  - Cons: ...\n\nBranch 2: {approach_2}\n  - Pros: ...\n  - Cons: ...\n\nBranch 3: {approach_3}\n  - Pros: ...\n  - Cons: ...\n\nAfter evaluating all branches, the best approach is...",
        "example": "For 'How to reduce cloud costs by 30%' → Explore: reserved instances, spot instances, right-sizing, serverless migration"
    },
    {
        "id": "structured-output",
        "name": "Structured Output / Format Constraint",
        "emoji": "📐",
        "summary": "Explicitly specify the output format (JSON, XML, table)",
        "best_for": "Data extraction, API responses, report generation",
        "template": "Extract the requested information and return it as valid JSON with the following schema:\n\n{{\n  \"field_1\": \"<description>\",\n  \"field_2\": [\"<list of items>\"],\n  \"field_3\": {{\n    \"subfield\": \"<value>\"\n  }}\n}}\n\nInput: {input_text}",
        "example": 'Extract all dates, amounts, and parties from this invoice as JSON → {"invoice_date": "2024-01-15", "total": 1250.00, "vendor": "Acme Corp"}'
    },
    {
        "id": "self-consistency",
        "name": "Self-Consistency / Multiple Paths",
        "emoji": "🔄",
        "summary": "Generate multiple answers and take majority vote",
        "best_for": "Factual questions, arithmetic, cases needing high accuracy",
        "template": "Solve the following problem. Generate {n} different solutions, then select the most consistent answer:\n\nProblem: {problem}\n\nSolution 1:\nSolution 2:\n...\nSolution {n}:\n\nAfter reviewing all solutions, the most consistent answer is:",
        "example": "For 'What is 17 × 24?' → Generate 3 solutions, validate they agree, report the consistent result."
    },
    {
        "id": "react",
        "name": "ReAct (Reasoning + Acting)",
        "emoji": "🤖",
        "summary": "Interleave reasoning steps with tool/action calls",
        "best_for": "Agentic tasks, tool use, multi-step research",
        "template": "Task: {task}\n\nThought: I need to break this down. First, I'll figure out what information I need.\nAction: {tool_name}\nAction Input: {tool_input}\nObservation: {tool_output}\n\nThought: Based on the observation, I now know...\nAction: {next_tool_name}\n...\n\nFinal Answer: {answer}",
        "example": "Task: 'What's the weather in Tokyo?' → Thought → Action(weather_api) → Observation → Final Answer"
    },
    {
        "id": "contrastive",
        "name": "Contrastive / Negative Prompting",
        "emoji": "⚡",
        "summary": "Tell the model what NOT to do alongside what to do",
        "best_for": "Safety, style control, avoiding common mistakes",
        "template": "DO:\n  - {positive_instruction_1}\n  - {positive_instruction_2}\n\nDO NOT:\n  - {negative_instruction_1}\n  - {negative_instruction_2}\n\nTask: {task}",
        "example": "DO: Write concisely, use active voice. DO NOT: Use jargon, exceed 3 paragraphs, include bullet points."
    },
    {
        "id": "step-back",
        "name": "Step-Back Prompting",
        "emoji": "↩️",
        "summary": "Ask the model to recall relevant principles first",
        "best_for": "Physics, law, medicine — tasks needing first principles",
        "template": "Before answering the specific question, let's recall the relevant principles:\n\nQuestion: {question}\n\nStep back: What are the fundamental principles or laws that apply here?\nPrinciples:\n1. {principle_1}\n2. {principle_2}\n\nNow applying these principles to the specific case:",
        "example": "Question about specific physics problem → First recall Newton's laws → Then apply to the specific scenario"
    },
    {
        "id": "reflection",
        "name": "Reflection / Self-Critique",
        "emoji": "🪞",
        "summary": "Ask the model to critique and refine its own output",
        "best_for": "Code review, writing polish, analytical writing",
        "template": "Generate an initial response to:\n{question}\n\nNow review your response critically:\n- Are there any errors or omissions?\n- Could any part be clearer or more accurate?\n- Are there alternative perspectives?\n\nRevised response:\n",
        "example": "Generate a code solution → Review for bugs, edge cases, style → Provide improved version"
    },
    {
        "id": "jigsaw",
        "name": "Jigsaw / Divide & Conquer",
        "emoji": "🧩",
        "summary": "Break a complex task into smaller sub-tasks",
        "best_for": "Large documents, complex analysis, multi-component tasks",
        "template": "This is a complex task. Let's break it down:\n\nTask: {task}\n\nSub-task 1: {sub_1}\nSub-task 2: {sub_2}\nSub-task 3: {sub_3}\n\nAfter completing each sub-task, synthesize the results:\n\nSynthesis:",
        "example": "Analyze this 50-page report → Break into: executive summary, key findings, methodology critique, recommendations"
    },
    {
        "id": "emotional",
        "name": "Emotional / Urgency Prompting",
        "emoji": "💪",
        "summary": "Add emotional stakes or urgency to improve performance",
        "best_for": "Tasks where maximum effort is desired from the model",
        "template": "This is extremely important to my career. I really need you to do your best work on this.\n\nTask: {task}\n\nTake a deep breath and work on this problem step-by-step.",
        "example": "Studies show emotional prompts can improve accuracy by 5-15% on complex reasoning tasks."
    },
    {
        "id": "meta-prompt",
        "name": "Meta-Prompting",
        "emoji": "🪆",
        "summary": "Ask the model to generate its own prompt for the task",
        "best_for": "Task decomposition, when unsure how to structure the request",
        "template": "I need to accomplish the following goal: {goal}\n\nBefore answering, please create a detailed plan for how you will approach this, including what information you need and what steps you'll take. Then execute the plan.\n\nPlan:\nStep 1: ...\nStep 2: ...\n\nExecuting plan:",
        "example": "Goal: 'Create a marketing strategy' → Model plans its approach first → Then executes each step"
    },
    {
        "id": "multi-shot-chain",
        "name": "Multi-Shot Chain / Progressive",
        "emoji": "⛓️",
        "summary": "Build complexity gradually across multiple exchanges",
        "best_for": "Teaching, complex coding, iterative refinement",
        "template": "[Turn 1] Start with the basics: {basic_question}\n\n[Turn 2] Now add complexity: {advanced_question}\n\n[Turn 3] Final challenge: {expert_question}\n\nLet's begin with Turn 1.",
        "example": "Start: 'Write a simple function' → Then: 'Add error handling' → Then: 'Optimize for performance'"
    },
    {
        "id": "constrained",
        "name": "Constrained / Budget-Aware",
        "emoji": "🎯",
        "summary": "Set explicit constraints on length, style, or content",
        "best_for": "Production systems, cost-sensitive tasks, APIs",
        "template": "You must respond in exactly {word_count} words or less. Use {tone} tone. Include the following required elements:\n- {element_1}\n- {element_2}\n\nTask: {task}",
        "example": "Summarize this email in under 50 words. Professional tone. Must include: action items, deadline."
    },
    {
        "id": "socratic",
        "name": "Socratic Questioning",
        "emoji": "❓",
        "summary": "Guide the model through questions instead of giving answers",
        "best_for": "Education, debugging, critical thinking development",
        "template": "I'm trying to understand {topic}. Instead of giving me the answer directly, guide me through questions:\n\nQuestion 1: What do I need to know first?\nQuestion 2: How does that relate to the next concept?\n...\n\nAfter I answer each question, provide the next one.",
        "example": "Instead of 'Here's how recursion works', ask 'What happens when a function calls itself? Why might that be useful?'"
    },
]

# ── Quality Analysis Rules ─────────────────────────────────────────────────
def analyze_prompt_quality(text: str) -> dict:
    """Analyze a prompt for common issues and strengths."""
    issues = []
    suggestions = []
    score = 100

    checks = {
        "too_short": {
            "check": len(text.strip().split()) < 5,
            "issue": "⚠️ Very short prompt — may lack context",
            "suggestion": "Add input examples, output format, and relevant context",
            "penalty": -15,
        },
        "no_format": {
            "check": not any(m in text.lower() for m in ["json", "xml", "list", "format", "output", "return"]),
            "issue": "⚠️ No output format specified",
            "suggestion": "Tell the model exactly what format to return (JSON, markdown, CSV, etc.)",
            "penalty": -10,
        },
        "ambiguous_pronouns": {
            "check": any(p in text.lower() for p in ["it should", "they should", "make it", "do it", "handle it"]),
            "issue": "⚠️ Ambiguous pronoun references — 'it', 'they', 'this' unclear",
            "suggestion": "Replace pronouns with specific nouns. Instead of 'make it better', say 'improve the error message'",
            "penalty": -8,
        },
        "no_context": {
            "check": len(text.split()) > 15 and not any(c in text.lower() for c in ["context", "background", "based on", "given that", "scenario"]),
            "issue": "⚠️ No background context provided",
            "suggestion": "Include a sentence of background: who the audience is, what's already been tried, what constraints exist",
            "penalty": -10,
        },
        "needs_examples": {
            "check": len(text.split()) > 20 and not any(e in text.lower() for e in ["example", "e.g.", "such as", "for instance", "like this"]),
            "issue": "⚠️ No examples provided for a non-trivial prompt",
            "suggestion": "Add 1-2 examples of what good output looks like",
            "penalty": -8,
        },
        "negativity": {
            "check": any(n in text.lower() for n in ["don't fail", "don't make mistakes", "don't be wrong", "never make", "avoid errors"]),
            "issue": "⚠️ Negative phrasing — tell the model what TO do, not what NOT to do",
            "suggestion": "Rephrase as positive instructions. Instead of 'Don't make errors', say 'Double-check all calculations'",
            "penalty": -5,
        },
        "no_constraints": {
            "check": not any(c in text.lower() for c in ["limit", "maximum", "minimum", "exactly", "within", "under", "up to", "at most", "no more than"]),
            "issue": "ℹ️ No length or scope constraints",
            "suggestion": "Add constraints like 'Answer in 3 bullet points' or 'Keep under 100 words'",
            "penalty": -5,
        },
        "vague_verb": {
            "check": any(v in text.lower().split() for v in ["handle", "deal with", "manage", "process", "do something about"]),
            "issue": "⚠️ Vague action verb — be specific about what the model should do",
            "suggestion": "Use precise verbs: 'analyze', 'extract', 'summarize', 'compare', 'generate', 'classify', 'translate'",
            "penalty": -8,
        },
        "multiple_tasks": {
            "check": len(re.findall(r'(and also|also need|additionally|in addition|moreover|furthermore)', text.lower())) >= 2,
            "issue": "⚠️ Multiple unrelated tasks in one prompt — split them",
            "suggestion": "Break into separate prompts or clearly list numbered sub-tasks",
            "penalty": -10,
        },
        "good_structure": {
            "check": any(s in text.lower() for s in ["step", "first", "then", "finally", "phase", "stage"]),
            "issue": "",
            "suggestion": "",
            "penalty": 0,
            "bonus": True,
        },
        "good_persona": {
            "check": any(p in text.lower() for p in ["you are", "act as", "you're an", "as a"]),
            "issue": "",
            "suggestion": "",
            "penalty": 0,
            "bonus": True,
        },
    }

    strengths = []
    for key, check in checks.items():
        if check["check"]:
            if check["penalty"] < 0:
                issues.append({"issue": check["issue"], "suggestion": check["suggestion"]})
                score += check["penalty"]
            else:
                if key == "good_structure":
                    strengths.append("✅ Well-structured with clear steps/phases")
                    score += 5
                elif key == "good_persona":
                    strengths.append("✅ Role/persona assigned to model")
                    score += 5

    # Bonus for length
    word_count = len(text.split())
    if word_count >= 50:
        strengths.append(f"✅ Good detail ({word_count} words)")
        score += 5

    score = max(0, min(100, score))

    return {
        "word_count": word_count,
        "char_count": len(text),
        "score": score,
        "grade": _grade(score),
        "strengths": strengths,
        "issues": issues,
    }


def _grade(score: int) -> str:
    if score >= 90:
        return "A"
    elif score >= 75:
        return "B"
    elif score >= 55:
        return "C"
    elif score >= 35:
        return "D"
    return "F"


# ── Token Estimation ───────────────────────────────────────────────────────
def estimate_tokens(text: str) -> int:
    """
    Estimate token count using a character-based heuristic.
    OpenAI-compatible tokenization averages ~4 characters per token.
    CJK characters are denser (~1.5 chars/token), so we adjust.
    """
    cjk = sum(1 for c in text if '\u4e00' <= c <= '\u9fff' or '\u3040' <= c <= '\u30ff' or '\uac00' <= c <= '\ud7af')
    if cjk > len(text) * 0.3:
        return math.ceil(len(text) / 1.8)
    return math.ceil(len(text) / 4.0)


def estimate_output_tokens(input_tokens: int, task_type: str = "general") -> int:
    """Estimate output tokens based on input and task type."""
    ratios = {
        "summarization": 0.2,
        "extraction": 0.15,
        "generation": 0.8,
        "analysis": 0.4,
        "code": 0.5,
        "translation": 0.6,
        "qa": 0.3,
        "general": 0.35,
    }
    ratio = ratios.get(task_type, 0.35)
    return max(50, math.ceil(input_tokens * ratio))


def calculate_costs(input_tokens: int, output_tokens: int) -> list:
    """Calculate costs across all providers."""
    results = []
    for p in PROVIDERS:
        inp_cost = (input_tokens / 1_000_000) * p["input"]
        out_cost = (output_tokens / 1_000_000) * p["output"]
        cached_cost = (input_tokens / 1_000_000) * p["cached_input"]
        total = inp_cost + out_cost
        total_cached = cached_cost + out_cost
        results.append({
            "provider_id": p["id"],
            "provider_name": p["name"],
            "input_cost": round(inp_cost, 6),
            "output_cost": round(out_cost, 6),
            "total_cost": round(total, 6),
            "total_cost_cached": round(total_cached, 6),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })
    return sorted(results, key=lambda x: x["total_cost"])


# ── Output Formatting ──────────────────────────────────────────────────────
def print_header(title: str, char: str = "━"):
    print(f"\n{BOLD}{BLUE}{title}{RESET}")
    print(f"{BLUE}{char * 60}{RESET}")


def print_cost_table(costs: list):
    """Print a formatted cost comparison table."""
    print(f"\n{'Provider':<32} {'Input $':>10} {'Output $':>10} {'Total $':>10} {'Cached $':>10}")
    print(f"{'─'*32} {'─'*10} {'─'*10} {'─'*10} {'─'*10}")
    for c in costs:
        name = c["provider_name"]
        inp = f"${c['input_cost']:.6f}"
        out = f"${c['output_cost']:.6f}"
        total = f"${c['total_cost']:.6f}"
        cached = f"${c['total_cost_cached']:.6f}"
        print(f"{name:<32} {inp:>10} {out:>10} {total:>10} {cached:>10}")


def print_pattern_detail(pattern: dict):
    """Print a single pattern with full detail."""
    p = pattern
    print(f"\n{p['emoji']} {BOLD}{p['name']}{RESET}")
    print(f"  {GRAY}{p['summary']}{RESET}")
    print(f"  {GREEN}Best for:{RESET} {p['best_for']}")
    print(f"\n  {YELLOW}Template:{RESET}")
    for line in p["template"].split("\n"):
        print(f"    {GRAY}{line}{RESET}")
    print(f"\n  {CYAN}Example:{RESET} {p['example']}")
    print()


def analyze_and_print(prompt_text: str, task_type: str = "general"):
    """Full analysis of a prompt with quality report and cost estimation."""
    prompt_text = prompt_text.strip()
    if not prompt_text:
        print(f"{RED}Error: Empty prompt{RESET}")
        return

    # Token estimation
    in_tokens = estimate_tokens(prompt_text)
    out_tokens = estimate_output_tokens(in_tokens, task_type)
    costs = calculate_costs(in_tokens, out_tokens)
    quality = analyze_prompt_quality(prompt_text)

    print_header("📝 PROMPT ANALYSIS REPORT")
    print(f"{BOLD}Prompt:{RESET} {prompt_text[:120]}{'...' if len(prompt_text) > 120 else ''}")
    print(f"{BOLD}Length:{RESET} {quality['word_count']} words, {quality['char_count']} chars")

    print_header("📊 TOKEN & COST ESTIMATION")
    print(f"{BOLD}Estimated tokens:{RESET}")
    print(f"  Input:  {in_tokens:>6,} tokens")
    print(f"  Output: {out_tokens:>6,} tokens (estimated, {task_type} task)")
    print(f"  Total:  {in_tokens + out_tokens:>6,} tokens")
    print()
    print_cost_table(costs)

    # Cheapest & most expensive
    cheapest = costs[0]
    priciest = costs[-1]
    diff_pct = ((priciest["total_cost"] - cheapest["total_cost"]) / max(cheapest["total_cost"], 0.000001)) * 100
    print(
        f"\n{GREEN}💰 Cheapest:{RESET} {cheapest['provider_name']} — ${cheapest['total_cost']:.6f}"
    )
    print(
        f"{RED}💰 Priciest:{RESET} {priciest['provider_name']} — ${priciest['total_cost']:.6f}"
    )
    print(f"{YELLOW}📊 Cost ratio:{RESET} {diff_pct:.0f}x between cheapest and priciest")

    print_header("✅ QUALITY SCORE")
    grade_color = GREEN if quality["grade"] in ("A", "B") else YELLOW if quality["grade"] == "C" else RED
    print(f"{BOLD}Score:{RESET} {grade_color}{quality['score']}/100 — Grade {quality['grade']}{RESET}")

    if quality["strengths"]:
        print(f"\n{GREEN}Strengths:{RESET}")
        for s in quality["strengths"]:
            print(f"  {s}")

    if quality["issues"]:
        print(f"\n{YELLOW}Issues & Suggestions:{RESET}")
        for iss in quality["issues"]:
            print(f"  {iss['issue']}")
            print(f"    💡 {iss['suggestion']}")
    else:
        print(f"\n{GREEN}No issues found — well-crafted prompt!{RESET}")

    # Recommended prompts
    print_header("🔍 RECOMMENDED PATTERNS")
    recs = recommend_patterns(prompt_text)
    for rec_name in recs[:3]:
        p = next(p for p in PATTERNS if p["name"] == rec_name)
        print(f"  {p['emoji']} {BOLD}{p['name']}{RESET} — {p['summary']}")

    return {
        "prompt": prompt_text,
        "analysis_time": datetime.now().isoformat(),
        "word_count": quality["word_count"],
        "char_count": quality["char_count"],
        "quality_score": quality["score"],
        "quality_grade": quality["grade"],
        "strengths": quality["strengths"],
        "issues": quality["issues"],
        "estimated_tokens": {"input": in_tokens, "output": out_tokens, "total": in_tokens + out_tokens},
        "recommended_patterns": recs[:3],
        "costs": costs,
    }


def recommend_patterns(text: str) -> list:
    """Given a prompt, recommend relevant patterns."""
    text_lower = text.lower()
    scored = []

    for p in PATTERNS:
        s = 0
        pid = p["id"]

        # Check keywords
        if any(w in text_lower for w in ["step by step", "reason", "think", "logic", "math", "calculate"]):
            if pid == "chain-of-thought":
                s += 3
        if any(w in text_lower for w in ["example", "sample", "like this", "similar to"]):
            if pid == "few-shot":
                s += 3
        if any(w in text_lower for w in ["role", "act as", "you are", "pretend", "expert"]):
            if pid == "persona":
                s += 3
        if any(w in text_lower for w in ["json", "xml", "csv", "table", "format", "structure"]):
            if pid == "structured-output":
                s += 3
        if any(w in text_lower for w in ["accurate", "precise", "correct", "verify", "check"]):
            if pid == "self-consistency":
                s += 2
        if any(w in text_lower for w in ["tool", "search", "look up", "api", "fetch", "browse"]):
            if pid == "react":
                s += 3
        if any(w in text_lower for w in ["don't", "avoid", "never", "without", "not"]):
            if pid == "contrastive":
                s += 2
        if any(w in text_lower for w in ["principle", "fundamental", "theory", "rule", "law"]):
            if pid == "step-back":
                s += 3
        if any(w in text_lower for w in ["review", "improve", "revise", "check", "refine"]):
            if pid == "reflection":
                s += 3
        if any(w in text_lower for w in ["complex", "large", "big", "many parts", "multiple"]):
            if pid == "jigsaw":
                s += 3
        if any(w in text_lower for w in ["important", "crucial", "critical", "urgent", "really need"]):
            if pid == "emotional":
                s += 2
        if any(w in text_lower for w in ["plan", "strategy", "approach", "how to"]):
            if pid == "meta-prompt":
                s += 2
        if any(w in text_lower for w in ["teach", "learn", "understand", "explain", "education"]):
            if pid == "socratic":
                s += 3
        if any(w in text_lower for w in ["limit", "max", "short", "concise", "brief", "word count"]):
            if pid == "constrained":
                s += 3
        if any(w in text_lower for w in ["first", "then", "finally", "gradually", "progressive"]):
            if pid == "multi-shot-chain":
                s += 3

        scored.append((s, p["name"]))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [name for s, name in scored if s > 0] or [p["name"] for p in PATTERNS[:3]]


def list_patterns():
    """List all available patterns."""
    print_header(f"🧠 PROMPT PATTERN LIBRARY ({len(PATTERNS)} patterns)")
    for p in PATTERNS:
        print(f"  {p['emoji']} {BOLD}{p['name']}{RESET}")
        print(f"     {GRAY}{p['summary']}{RESET}")
        print(f"     {GREEN}→{RESET} {p['best_for']}")
        print()


def export_json(data: dict):
    """Export analysis data to JSON file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    full_data = {
        "tool": "Prompt Cost Analyzer & Pattern Library",
        "generated": datetime.now().isoformat(),
        "category": "ai_agent",
        "patterns_count": len(PATTERNS),
        "providers_count": len(PROVIDERS),
        "patterns": PATTERNS,
        "providers": PROVIDERS,
        "last_analysis": data,
    }
    with open(JSON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(full_data, f, indent=2, ensure_ascii=False)
    return JSON_OUTPUT


# ── Main CLI ───────────────────────────────────────────────────────────────
import re


def main():
    parser = argparse.ArgumentParser(
        description="Prompt Cost Analyzer & Pattern Library",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --prompt "Summarize this text"           Analyze a single prompt
  %(prog)s --prompt "Explain X" --task code         Analyze with code task type
  %(prog)s --compare "v1" "v2"                      Compare two prompts
  %(prog)s --file prompt.txt                         Analyze from file
  %(prog)s --patterns                                List all patterns
  %(prog)s --pattern cot                             Show a specific pattern
  %(prog)s --json                                    Export all data as JSON
  %(prog)s --interactive                             Interactive mode
  %(prog)s --cheapest "My prompt"                    Just show cheapest provider
        """,
    )

    parser.add_argument("--prompt", "-p", type=str, help="Prompt text to analyze")
    parser.add_argument("--file", "-f", type=str, help="Read prompt from file")
    parser.add_argument("--compare", nargs=2, metavar=("PROMPT_A", "PROMPT_B"), help="Compare two prompts")
    parser.add_argument("--task", type=str, default="general",
                        choices=["general", "summarization", "extraction", "generation", "analysis", "code", "translation", "qa"],
                        help="Type of task (affects output token estimation)")
    parser.add_argument("--patterns", "-l", action="store_true", help="List all prompt patterns")
    parser.add_argument("--pattern", "-pt", type=str, help="Show details of a specific pattern (ID or name)")
    parser.add_argument("--json", action="store_true", help="Export all data as JSON")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive menu mode")
    parser.add_argument("--cheapest", type=str, help="Quick: just show cheapest provider for this prompt")

    args = parser.parse_args()

    # No args → interactive
    if len(sys.argv) == 1:
        args.interactive = True

    # ── Interactive mode ──
    if args.interactive:
        print(f"\n{BOLD}{BLUE}🧠 Prompt Cost Analyzer & Pattern Library{RESET}")
        print(f"{GRAY}Interactive Mode{RESET}")
        print(f"{'─'*60}")
        while True:
            print(f"\n{BOLD}Menu:{RESET}")
            print(f"  1. Analyze a prompt")
            print(f"  2. List all patterns ({len(PATTERNS)})")
            print(f"  3. View a specific pattern")
            print(f"  4. Compare two prompts")
            print(f"  5. Export data as JSON")
            print(f"  6. Quit")
            choice = input(f"\n{BOLD}Choose (1-6):{RESET} ").strip()

            if choice == "1":
                pt = input("Enter prompt text: ").strip()
                if pt:
                    analyze_and_print(pt, args.task)
            elif choice == "2":
                list_patterns()
            elif choice == "3":
                pid = input("Enter pattern ID or name: ").strip().lower()
                for p in PATTERNS:
                    if pid in (p["id"], p["name"].lower()):
                        print_pattern_detail(p)
                        break
                else:
                    print(f"{RED}Pattern not found{RESET}")
            elif choice == "4":
                a = input("Prompt A: ").strip()
                b = input("Prompt B: ").strip()
                if a and b:
                    compare_two(a, b, args.task)
            elif choice == "5":
                result = analyze_and_print("Sample analysis", "general")
                path = export_json(result if isinstance(result, dict) else {})
                print(f"\n{GREEN}Data exported to: {path}{RESET}")
            elif choice == "6":
                print(f"\n{GREEN}Bye!{RESET}")
                break
        return

    # ── JSON export ──
    if args.json:
        dummy = analyze_and_print("Sample prompt for data export — token cost estimation for LLM workflows.", args.task)
        result = dummy if isinstance(dummy, dict) else {}
        path = export_json(result)
        print(f"\n{GREEN}Data exported to: {path}{RESET}")
        return

    # ── List patterns ──
    if args.patterns:
        list_patterns()
        return

    # ── Show specific pattern ──
    if args.pattern:
        pid = args.pattern.lower()
        for p in PATTERNS:
            if pid in (p["id"], p["name"].lower()):
                print_pattern_detail(p)
                return
        print(f"{RED}Pattern '{args.pattern}' not found. Use --patterns to list all.{RESET}")
        sys.exit(1)

    # ── Cheapest provider quick check ──
    if args.cheapest:
        tokens = estimate_tokens(args.cheapest.strip())
        out_tokens = estimate_output_tokens(tokens, args.task)
        costs = calculate_costs(tokens, out_tokens)
        cheapest = costs[0]
        print(f"Tokens: {tokens} in / {out_tokens} out")
        print(f"Cheapest: {cheapest['provider_name']} — ${cheapest['total_cost']:.6f}")
        print(f"Priciest: {costs[-1]['provider_name']} — ${costs[-1]['total_cost']:.6f}")
        return

    # ── File input ──
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                prompt_text = f.read()
        except FileNotFoundError:
            print(f"{RED}File not found: {args.file}{RESET}")
            sys.exit(1)
        result = analyze_and_print(prompt_text, args.task)
        if isinstance(result, dict):
            export_json(result)
        return

    # ── Compare two prompts ──
    if args.compare:
        compare_two(args.compare[0], args.compare[1], args.task)
        return

    # ── Single prompt ──
    if args.prompt:
        result = analyze_and_print(args.prompt, args.task)
        if isinstance(result, dict):
            export_json(result)
        return


def compare_two(a: str, b: str, task_type: str = "general"):
    """Compare two prompts side by side."""
    print_header("🆚 PROMPT COMPARISON")

    for label, text in [("A", a), ("B", b)]:
        print(f"\n{BOLD}Prompt {label}:{RESET}")
        in_tok = estimate_tokens(text)
        out_tok = estimate_output_tokens(in_tok, task_type)
        quality = analyze_prompt_quality(text)
        costs = calculate_costs(in_tok, out_tok)
        cheapest = costs[0]
        priciest = costs[-1]

        print(f"  Words: {quality['word_count']} | Chars: {quality['char_count']}")
        print(f"  Tokens: {in_tok} in → {out_tok} out")
        print(f"  Quality: {quality['score']}/100 — Grade {quality['grade']}")
        print(f"  Cheapest: {cheapest['provider_name']} (${cheapest['total_cost']:.6f})")
        print(f"  Priciest: {priciest['provider_name']} (${priciest['total_cost']:.6f})")
        if quality["issues"]:
            print(f"  Issues: {len(quality['issues'])}")
            for iss in quality["issues"]:
                print(f"    • {iss['issue']}")

    # Winner
    qa = analyze_prompt_quality(a)
    qb = analyze_prompt_quality(b)
    winner = "A" if qa["score"] > qb["score"] else "B" if qb["score"] > qa["score"] else "tie"
    if winner != "tie":
        print(f"\n{GREEN}🏆 Winner: Prompt {winner}{RESET}")
    else:
        print(f"\n{YELLOW}🤝 Tie — both prompts scored similarly{RESET}")


if __name__ == "__main__":
    main()
