"""
Evaluation Suite — Run this to test your agent's accuracy.
Usage: python eval/run_eval.py
"""
 
import sys
import os
import json
import time
 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 
from agent.graph import run_agent
 
# ─── 20 Test Questions ────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "question": "What is RAG in artificial intelligence?",
        "expected_keywords": ["retrieval", "augmented", "generation", "vector", "embedding"],
        "min_sources": 1
    },
    {
        "question": "What is LangChain used for?",
        "expected_keywords": ["language model", "chain", "agent", "tool", "llm"],
        "min_sources": 1
    },
    {
        "question": "What is ChromaDB?",
        "expected_keywords": ["vector", "database", "embedding", "open source"],
        "min_sources": 1
    },
    {
        "question": "How does Tavily API work?",
        "expected_keywords": ["search", "api", "ai", "results", "web"],
        "min_sources": 1
    },
    {
        "question": "What is the difference between LangChain and LangGraph?",
        "expected_keywords": ["graph", "state", "node", "workflow", "agent"],
        "min_sources": 1
    },
    {
        "question": "What are AI agents?",
        "expected_keywords": ["autonomous", "tool", "decision", "llm", "action"],
        "min_sources": 1
    },
    {
        "question": "What is sentence transformers?",
        "expected_keywords": ["embedding", "sentence", "bert", "semantic", "similarity"],
        "min_sources": 1
    },
    {
        "question": "What is vector similarity search?",
        "expected_keywords": ["cosine", "distance", "nearest", "vector", "embedding"],
        "min_sources": 1
    },
    {
        "question": "What is prompt engineering?",
        "expected_keywords": ["prompt", "llm", "instruction", "output", "context"],
        "min_sources": 1
    },
    {
        "question": "What is the ReAct pattern in AI agents?",
        "expected_keywords": ["reason", "act", "thought", "action", "observation"],
        "min_sources": 1
    },
    {
        "question": "What is Streamlit used for?",
        "expected_keywords": ["python", "web", "app", "data", "deploy"],
        "min_sources": 1
    },
    {
        "question": "What are large language models?",
        "expected_keywords": ["transformer", "token", "training", "gpt", "text"],
        "min_sources": 1
    },
    {
        "question": "What is fine-tuning in machine learning?",
        "expected_keywords": ["pretrained", "dataset", "train", "model", "weights"],
        "min_sources": 1
    },
    {
        "question": "What is MLOps?",
        "expected_keywords": ["deployment", "pipeline", "model", "monitor", "production"],
        "min_sources": 1
    },
    {
        "question": "What is Docker used for in AI projects?",
        "expected_keywords": ["container", "deploy", "environment", "image", "isolated"],
        "min_sources": 1
    },
    {
        "question": "What is the difference between supervised and unsupervised learning?",
        "expected_keywords": ["label", "cluster", "training", "classification", "pattern"],
        "min_sources": 1
    },
    {
        "question": "What is Hugging Face?",
        "expected_keywords": ["model", "transformer", "open source", "nlp", "hub"],
        "min_sources": 1
    },
    {
        "question": "What is a transformer architecture?",
        "expected_keywords": ["attention", "encoder", "decoder", "self-attention", "neural"],
        "min_sources": 1
    },
    {
        "question": "What is the difference between GPT-4 and Gemini?",
        "expected_keywords": ["openai", "google", "multimodal", "model", "benchmark"],
        "min_sources": 1
    },
    {
        "question": "What is cosine similarity?",
        "expected_keywords": ["vector", "angle", "dot product", "similarity", "distance"],
        "min_sources": 1
    },
]
 
 
# ─── Evaluator ────────────────────────────────────────────────────────────────
 
def evaluate_answer(report: str, expected_keywords: list, sources: list, min_sources: int) -> dict:
    """Check if the report contains expected keywords and enough sources."""
    report_lower = report.lower()
 
    # Keyword check
    found_keywords = [kw for kw in expected_keywords if kw.lower() in report_lower]
    keyword_score = len(found_keywords) / len(expected_keywords)
 
    # Source check
    source_ok = len(sources) >= min_sources
 
    # Overall pass: needs 60%+ keywords AND at least min_sources
    passed = keyword_score >= 0.6 and source_ok
 
    return {
        "passed": passed,
        "keyword_score": round(keyword_score * 100),
        "found_keywords": found_keywords,
        "missing_keywords": [kw for kw in expected_keywords if kw not in found_keywords],
        "sources_found": len(sources),
        "source_ok": source_ok
    }
 
 
def run_evaluation(test_cases: list = TEST_CASES, max_tests: int = None):
    """Run all test cases and print a report."""
    cases = test_cases[:max_tests] if max_tests else test_cases
 
    print("=" * 60)
    print("🧪 RESEARCH AGENT EVALUATION SUITE")
    print(f"   Running {len(cases)} test cases...")
    print("=" * 60)
 
    results = []
    passed = 0
 
    for i, case in enumerate(cases):
        print(f"\n[{i+1}/{len(cases)}] {case['question'][:60]}...")
 
        try:
            start = time.time()
            result = run_agent(case["question"])
            elapsed = round(time.time() - start, 1)
 
            eval_result = evaluate_answer(
                report=result.get("final_report", ""),
                expected_keywords=case["expected_keywords"],
                sources=result.get("sources", []),
                min_sources=case["min_sources"]
            )
 
            status = "✅ PASS" if eval_result["passed"] else "❌ FAIL"
            print(f"   {status} | Keywords: {eval_result['keyword_score']}% | Sources: {eval_result['sources_found']} | Time: {elapsed}s")
 
            if not eval_result["passed"]:
                print(f"   Missing: {eval_result['missing_keywords']}")
 
            if eval_result["passed"]:
                passed += 1
 
            results.append({
                "question": case["question"],
                **eval_result,
                "time_seconds": elapsed
            })
 
        except Exception as e:
            print(f"   ❌ ERROR: {e}")
            results.append({
                "question": case["question"],
                "passed": False,
                "error": str(e)
            })
 
    # ─── Final Summary ────────────────────────────────────────────────────────
    total = len(cases)
    accuracy = round((passed / total) * 100, 1)
 
    print("\n" + "=" * 60)
    print("📊 EVALUATION RESULTS")
    print("=" * 60)
    print(f"   Total Tests:  {total}")
    print(f"   Passed:       {passed}")
    print(f"   Failed:       {total - passed}")
    print(f"   Accuracy:     {accuracy}%")
    print("=" * 60)
 
    # Save results to JSON
    output_path = "eval/results.json"
    os.makedirs("eval", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "summary": {
                "total": total,
                "passed": passed,
                "accuracy": accuracy
            },
            "results": results
        }, f, indent=2)
 
    print(f"\n💾 Full results saved to: {output_path}")
    return accuracy
 
 
if __name__ == "__main__":
    # Run only 5 tests by default to save API quota
    # Change to None to run all 20
    run_evaluation(max_tests=5)