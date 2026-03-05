import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rag_pipeline import answer as rag_answer


def load_eval_set(eval_path: Path, max_items: int = None) -> List[Dict[str, Any]]:
    raw = eval_path.read_bytes()
    text = ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-16", errors="ignore")

    items: List[Dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        items.append(obj)
        if max_items is not None and len(items) >= max_items:
            break
    return items


def normalize_text(text: str) -> str:
    value = (text or "").lower()
    value = re.sub(r"[^a-z0-9\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def unique_preserve_order(values: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for v in values:
        if not v:
            continue
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def extract_expected_parent_asins(sources: Any) -> List[str]:
    parent_asins: List[str] = []
    if isinstance(sources, list):
        for src in sources:
            if isinstance(src, dict):
                asin = str(src.get("parent_asin") or "").strip()
                if asin:
                    parent_asins.append(asin)
            elif isinstance(src, str):
                src_str = src.strip()
                if src_str:
                    parent_asins.append(src_str)
    return unique_preserve_order(parent_asins)


def normalize_retrieved_chunks(chunks: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    if not isinstance(chunks, list):
        return normalized

    for ch in chunks:
        if not isinstance(ch, dict):
            continue
        parent_asin = str(ch.get("parent_asin") or "").strip()
        title = str(ch.get("title") or "").strip()
        chunk_id = str(ch.get("chunk_id") or ch.get("id") or "").strip()
        score_raw = ch.get("score")
        score = None
        try:
            if score_raw is not None:
                score = float(score_raw)
        except Exception:
            score = None

        text_value = ch.get("text")
        if text_value is None:
            text_value = ch.get("chunk_text")
        text = str(text_value or "").strip()
        if len(text) > 800:
            text = text[:800] + "..."

        normalized.append(
            {
                "parent_asin": parent_asin,
                "title": title,
                "chunk_id": chunk_id,
                "score": score,
                "text": text,
            }
        )
    return normalized


def extract_cited_parent_asins(llm_answer: str, trace: Dict[str, Any]) -> List[str]:
    cited: List[str] = []

    raw_citations = trace.get("citations_emitted") if isinstance(trace, dict) else None
    if isinstance(raw_citations, list):
        for c in raw_citations:
            if isinstance(c, dict):
                asin = str(c.get("parent_asin") or "").strip()
                if asin:
                    cited.append(asin)
            elif isinstance(c, str):
                s = c.strip()
                if s:
                    cited.append(s)

    answer_upper = (llm_answer or "").upper()
    for asin in re.findall(r"\bB0[A-Z0-9]{8}\b", answer_upper):
        cited.append(asin)

    for asin in re.findall(r"PARENT[_\s-]?ASIN\s*[:=]\s*([A-Z0-9]{10})", answer_upper):
        cited.append(asin)

    retrieved_chunks = normalize_retrieved_chunks(trace.get("retrieved_chunks") if isinstance(trace, dict) else [])
    citation_indices = re.findall(r"\[(\d+)\]", llm_answer or "")
    for m in citation_indices:
        idx = int(m)
        if 1 <= idx <= len(retrieved_chunks):
            asin = str(retrieved_chunks[idx - 1].get("parent_asin") or "").strip()
            if asin:
                cited.append(asin)

    return unique_preserve_order(cited)


def score_answer_overlap(predicted: str, ground_truth: str) -> int:
    pred_norm = normalize_text(predicted)
    gold_norm = normalize_text(ground_truth)

    if not pred_norm or not gold_norm:
        return 0

    if pred_norm == gold_norm:
        return 2

    if gold_norm in pred_norm or pred_norm in gold_norm:
        shorter = min(len(pred_norm), len(gold_norm))
        longer = max(len(pred_norm), len(gold_norm))
        if longer > 0 and (shorter / longer) >= 0.6:
            return 2
        return 1

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    if not pred_tokens or not gold_tokens:
        return 0

    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    overlap = pred_set.intersection(gold_set)

    if not overlap:
        return 0

    precision = len(overlap) / len(pred_set)
    recall = len(overlap) / len(gold_set)
    f1 = 0.0
    if (precision + recall) > 0:
        f1 = (2.0 * precision * recall) / (precision + recall)

    if f1 >= 0.6 or recall >= 0.7:
        return 2
    if f1 >= 0.35 or recall >= 0.45:
        return 1
    return 0


def is_refusal_answer(answer: str) -> bool:
    norm = normalize_text(answer)
    refusal_patterns = [
        "do not have enough information",
        "don t have enough information",
        "not available in the catalog",
        "not in the catalog",
        "i don t know",
        "cannot find",
        "can t find",
        "no information",
        "unknown",
    ]
    for pattern in refusal_patterns:
        if pattern in norm:
            return True
    return False


def compute_metrics(
    expected_parent_asins: List[str],
    retrieved_parent_asins: List[str],
    cited_parent_asins: List[str],
    llm_answer: str,
    ground_truth_answer: str,
    top_k: int,
) -> Dict[str, Any]:
    expected_set = set(expected_parent_asins)
    retrieved_set = set(retrieved_parent_asins)
    cited_set = set(cited_parent_asins)

    retrieval_hit_at_k = 1 if any(asin in expected_set for asin in retrieved_parent_asins) else 0

    gold_rank = 0
    for rank, asin in enumerate(retrieved_parent_asins, start=1):
        if asin in expected_set:
            gold_rank = rank
            break

    denom = top_k if top_k > 0 else 1
    expected_in_retrieved = sum(1 for asin in retrieved_parent_asins if asin in expected_set)
    context_precision_at_k = expected_in_retrieved / denom

    subset_ok = cited_set.issubset(retrieved_set)
    expected_cited = any(asin in expected_set for asin in cited_parent_asins)
    if retrieval_hit_at_k == 1:
        citation_accuracy = 1 if (subset_ok and expected_cited) else 0
    else:
        citation_accuracy = 1 if subset_ok else 0

    answer_accuracy = score_answer_overlap(llm_answer, ground_truth_answer)

    citations_outside_retrieval = any(asin not in retrieved_set for asin in cited_parent_asins)
    hallucination_flag = 1 if ((retrieval_hit_at_k == 0 and not is_refusal_answer(llm_answer)) or citations_outside_retrieval) else 0

    if retrieval_hit_at_k == 0:
        error_type = "retrieval_error"
    elif retrieval_hit_at_k == 1 and answer_accuracy == 0:
        error_type = "generation_error"
    elif answer_accuracy >= 1 and citation_accuracy == 0:
        error_type = "citation_error"
    elif hallucination_flag == 1:
        error_type = "guardrail/hallucination_error"
    else:
        error_type = "ok"

    return {
        "retrieval_hit_at_k": retrieval_hit_at_k,
        "gold_rank": gold_rank,
        "context_precision_at_k": context_precision_at_k,
        "citation_accuracy": citation_accuracy,
        "answer_accuracy": answer_accuracy,
        "hallucination_flag": hallucination_flag,
        "error_type": error_type,
        "num_retrieved": len(retrieved_parent_asins),
        "num_expected": len(expected_parent_asins),
        "num_cited": len(cited_parent_asins),
    }


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = [
        "eval_id",
        "intent",
        "question",
        "ground_truth_answer",
        "llm_answer",
        "expected_parent_asins",
        "retrieved_parent_asins",
        "cited_parent_asins",
        "retrieval_hit_at_k",
        "gold_rank",
        "context_precision_at_k",
        "answer_accuracy",
        "citation_accuracy",
        "hallucination_flag",
        "error_type",
        "retrieval_ms",
        "llm_ms",
        "total_ms",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def safe_float(value: Any) -> Any:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def summarize(records: List[Dict[str, Any]], top_k: int) -> None:
    if not records:
        print("No evaluation records to summarize.")
        return

    n = len(records)
    retrieval_rate = sum(r.get("retrieval_hit_at_k", 0) for r in records) / n
    avg_context_precision = sum(r.get("context_precision_at_k", 0.0) for r in records) / n
    avg_gold_rank = sum(r.get("gold_rank", 0) for r in records) / n
    citation_rate = sum(r.get("citation_accuracy", 0) for r in records) / n
    strong_answer_rate = sum(1 for r in records if r.get("answer_accuracy", 0) == 2) / n
    hallucination_rate = sum(r.get("hallucination_flag", 0) for r in records) / n

    mrr = 0.0
    for r in records:
        rank = int(r.get("gold_rank", 0) or 0)
        if rank > 0:
            mrr += 1.0 / rank
    mrr /= n

    print("\n=== Aggregate Summary ===")
    print(f"items: {n}")
    print(f"top_k: {top_k}")
    print(f"retrieval_hit@k: {retrieval_rate:.4f}")
    print(f"avg_context_precision@k: {avg_context_precision:.4f}")
    print(f"avg_gold_rank: {avg_gold_rank:.4f}")
    print(f"mrr: {mrr:.4f}")
    print(f"citation_accuracy_rate: {citation_rate:.4f}")
    print(f"answer_accuracy_2_rate: {strong_answer_rate:.4f}")
    print(f"hallucination_rate: {hallucination_rate:.4f}")

    by_intent: Dict[str, Dict[str, float]] = {}
    for r in records:
        intent = str(r.get("intent") or "unknown")
        if intent not in by_intent:
            by_intent[intent] = {
                "count": 0.0,
                "retrieval": 0.0,
                "citation": 0.0,
                "hallucination": 0.0,
                "answer2": 0.0,
            }
        by_intent[intent]["count"] += 1.0
        by_intent[intent]["retrieval"] += float(r.get("retrieval_hit_at_k", 0) or 0)
        by_intent[intent]["citation"] += float(r.get("citation_accuracy", 0) or 0)
        by_intent[intent]["hallucination"] += float(r.get("hallucination_flag", 0) or 0)
        by_intent[intent]["answer2"] += 1.0 if int(r.get("answer_accuracy", 0) or 0) == 2 else 0.0

    print("\n=== Breakdown by Intent ===")
    for intent, stats in sorted(by_intent.items(), key=lambda x: x[0]):
        count = max(stats["count"], 1.0)
        print(
            f"{intent}: n={int(stats['count'])}, "
            f"retrieval_hit@k={stats['retrieval']/count:.4f}, "
            f"citation_acc={stats['citation']/count:.4f}, "
            f"answer_acc2={stats['answer2']/count:.4f}, "
            f"hallucination={stats['hallucination']/count:.4f}"
        )


def show_failures(records: List[Dict[str, Any]], n: int) -> None:
    if n <= 0:
        return
    failures = [r for r in records if str(r.get("error_type") or "") != "ok"]
    if not failures:
        print("\nNo failures to display.")
        return

    print(f"\n=== Top {min(n, len(failures))} Failures ===")
    for i, rec in enumerate(failures[:n], start=1):
        print(f"\n[{i}] eval_id={rec.get('eval_id')} intent={rec.get('intent')} error_type={rec.get('error_type')}")
        print(f"question: {rec.get('query')}")
        print(f"expected_parent_asins: {', '.join(rec.get('expected_sources', []))}")
        print(f"retrieved_parent_asins: {', '.join(rec.get('retrieved_parent_asins', []))}")
        print(f"cited_parent_asins: {', '.join(rec.get('cited_parent_asins', []))}")
        print(f"answer_accuracy: {rec.get('answer_accuracy')} | citation_accuracy: {rec.get('citation_accuracy')}")

        retrieved = rec.get("retrieved_chunks", [])
        if isinstance(retrieved, list) and retrieved:
            print("retrieved_titles:")
            for ch in retrieved:
                if isinstance(ch, dict):
                    print(f"- {ch.get('title', '')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RAG evaluation on a JSONL set and export traces + metrics.")
    parser.add_argument("--eval_path", default="./evaluation_set.jsonl")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--out_dir", default="./runs")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--show_failures", nargs="?", const=5, type=int, default=0)
    return parser


def resolve_eval_path(eval_path_arg: str) -> Path:
    candidate = Path(eval_path_arg)
    if candidate.exists():
        return candidate

    fallback = Path("data") / Path(eval_path_arg).name
    if fallback.exists():
        return fallback

    return candidate


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    eval_path = resolve_eval_path(args.eval_path)
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {eval_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_items = load_eval_set(eval_path, max_items=args.max_items)
    if not eval_items:
        raise RuntimeError("No evaluation items found.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_jsonl_path = out_dir / f"eval_run_{timestamp}.jsonl"
    run_csv_path = out_dir / f"eval_results_{timestamp}.csv"

    full_records: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    for idx, item in enumerate(eval_items, start=1):
        eval_id = str(item.get("id") or f"row_{idx}")
        intent = str(item.get("intent") or "unknown")
        query = str(item.get("question") or "")
        ground_truth_answer = str(item.get("ground_truth_answer") or "")
        expected_parent_asins = extract_expected_parent_asins(item.get("sources"))

        trace: Dict[str, Any] = {}
        llm_answer = ""
        rag_error = None

        item_start = time.perf_counter()
        try:
            rag_output = rag_answer(query, top_k=args.top_k, return_trace=True)
            if isinstance(rag_output, tuple) and len(rag_output) == 2:
                llm_answer = str(rag_output[0] or "")
                trace = rag_output[1] if isinstance(rag_output[1], dict) else {}
            else:
                llm_answer = str(rag_output or "")
                trace = {}
        except Exception as exc:
            rag_error = str(exc)
            llm_answer = f"RAG pipeline error: {exc}"
            trace = {}

        fallback_total_ms = round((time.perf_counter() - item_start) * 1000.0, 3)

        retrieved_chunks = normalize_retrieved_chunks(trace.get("retrieved_chunks") if isinstance(trace, dict) else [])
        retrieved_parent_asins = unique_preserve_order([
            str(ch.get("parent_asin") or "").strip() for ch in retrieved_chunks if str(ch.get("parent_asin") or "").strip()
        ])

        cited_parent_asins = extract_cited_parent_asins(llm_answer, trace)

        metrics = compute_metrics(
            expected_parent_asins=expected_parent_asins,
            retrieved_parent_asins=retrieved_parent_asins,
            cited_parent_asins=cited_parent_asins,
            llm_answer=llm_answer,
            ground_truth_answer=ground_truth_answer,
            top_k=args.top_k,
        )

        retrieval_ms = safe_float(trace.get("retrieval_ms") if isinstance(trace, dict) else None)
        llm_ms = safe_float(trace.get("llm_ms") if isinstance(trace, dict) else None)
        total_ms = safe_float(trace.get("total_ms") if isinstance(trace, dict) else None)
        if total_ms is None:
            total_ms = fallback_total_ms

        record = {
            "eval_id": eval_id,
            "intent": intent,
            "query": query,
            "ground_truth_answer": ground_truth_answer,
            "expected_sources": expected_parent_asins,
            "retrieved_chunks": retrieved_chunks,
            "retrieved_parent_asins": retrieved_parent_asins,
            "final_prompt": str(trace.get("final_prompt") or "") if isinstance(trace, dict) else "",
            "llm_answer": llm_answer,
            "citations_emitted": trace.get("citations_emitted", []) if isinstance(trace, dict) else [],
            "cited_parent_asins": cited_parent_asins,
            "retrieval_ms": retrieval_ms,
            "llm_ms": llm_ms,
            "total_ms": total_ms,
            "rag_error": rag_error,
        }
        record.update(metrics)

        full_records.append(record)

        csv_rows.append(
            {
                "eval_id": eval_id,
                "intent": intent,
                "question": query,
                "ground_truth_answer": ground_truth_answer,
                "llm_answer": llm_answer,
                "expected_parent_asins": " | ".join(expected_parent_asins),
                "retrieved_parent_asins": " | ".join(retrieved_parent_asins),
                "cited_parent_asins": " | ".join(cited_parent_asins),
                "retrieval_hit_at_k": record.get("retrieval_hit_at_k"),
                "gold_rank": record.get("gold_rank"),
                "context_precision_at_k": record.get("context_precision_at_k"),
                "answer_accuracy": record.get("answer_accuracy"),
                "citation_accuracy": record.get("citation_accuracy"),
                "hallucination_flag": record.get("hallucination_flag"),
                "error_type": record.get("error_type"),
                "retrieval_ms": retrieval_ms if retrieval_ms is not None else "",
                "llm_ms": llm_ms if llm_ms is not None else "",
                "total_ms": total_ms if total_ms is not None else "",
            }
        )

    write_jsonl(run_jsonl_path, full_records)
    write_csv(run_csv_path, csv_rows)

    print(f"Wrote JSONL trace: {run_jsonl_path}")
    print(f"Wrote CSV summary: {run_csv_path}")

    summarize(full_records, args.top_k)
    show_failures(full_records, int(args.show_failures or 0))


if __name__ == "__main__":
    main()
