import argparse
import html
import json
import logging
import math
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

TARGET_WORDS = 700
MAX_WORDS = 1100
OVERLAP_WORDS = 100
PROGRESS_EVERY = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data.jsonl")
    parser.add_argument("--collection", default="home_kitchen_products")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--upsert-batch", type=int, default=256)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--summary-examples", type=int, default=3)
    parser.add_argument("--recreate-collection", action="store_true")
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_device(device_arg: str) -> str:
    if device_arg == "cpu":
        return "cpu"
    if device_arg == "cuda":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def read_jsonl_lines(path: Path) -> Tuple[List[str], str]:
    raw = path.read_bytes()
    try:
        decoded = raw.decode("utf-16")
        return decoded.splitlines(), "utf-16"
    except UnicodeError:
        decoded = raw.decode("utf-8", errors="ignore")
        return decoded.splitlines(), "utf-8(ignore)"


def to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return str(value)


def clean_text(value: Any) -> str:
    text = to_text(value)
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_float(value: Any, field: str, row_index: int) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = clean_text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        m = re.search(r"-?\d+(?:[\.,]\d+)?", text)
        if m:
            try:
                return float(m.group(0).replace(",", "."))
            except ValueError:
                pass
    logging.warning("Row %s: could not parse %s=%r", row_index, field, value)
    return None


def parse_int(value: Any, field: str, row_index: int) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = clean_text(value)
    if not text:
        return None
    m = re.search(r"-?\d+", text.replace(",", ""))
    if m:
        try:
            return int(m.group(0))
        except ValueError:
            pass
    logging.warning("Row %s: could not parse %s=%r", row_index, field, value)
    return None


def parse_price(value: Any, row_index: int) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = clean_text(value)
    if not text:
        return None
    cleaned = re.sub(r"[^0-9,\.\-]", "", text)
    if not cleaned or cleaned in {"-", ".", ",", "-,", "-."}:
        logging.warning("Row %s: could not parse price=%r", row_index, value)
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned and "." not in cleaned:
        if cleaned.count(",") == 1 and len(cleaned.split(",")[-1]) in {1, 2}:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") > 1:
        last = cleaned.rfind(".")
        cleaned = cleaned[:last].replace(".", "") + cleaned[last:]
    try:
        return float(cleaned)
    except ValueError:
        logging.warning("Row %s: could not parse price=%r", row_index, value)
        return None


def normalize_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        candidates = value
    else:
        candidates = [value]
    result: List[str] = []
    for item in candidates:
        text = clean_text(item)
        if text:
            result.append(text)
    return result


def normalize_description(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        parts = [clean_text(x) for x in value]
        parts = [p for p in parts if p]
        return " ".join(parts).strip()
    return clean_text(value)


def truncate_value(text: str, max_len: int = 220) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def flatten_details(value: Any) -> str:
    if value is None:
        return ""
    pairs: List[str] = []
    if isinstance(value, dict):
        iterator = value.items()
    else:
        text = clean_text(value)
        return text
    for key, val in iterator:
        key_text = clean_text(key)
        if not key_text:
            continue
        if isinstance(val, list):
            val_parts = [clean_text(v) for v in val]
            val_text = " | ".join([p for p in val_parts if p])
        elif isinstance(val, dict):
            nested_parts: List[str] = []
            for nk, nv in val.items():
                nk_text = clean_text(nk)
                nv_text = clean_text(nv)
                if nk_text and nv_text:
                    nested_parts.append(f"{nk_text}:{nv_text}")
            val_text = " | ".join(nested_parts)
        else:
            val_text = clean_text(val)
        if not val_text:
            continue
        pairs.append(f"{key_text}={truncate_value(val_text)}")
    return "; ".join(pairs)


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def last_words(text: str, n_words: int) -> str:
    words = re.findall(r"\S+", text)
    if not words:
        return ""
    if len(words) <= n_words:
        return " ".join(words)
    return " ".join(words[-n_words:])


def normalize_chunk_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    compact: List[str] = []
    prev_blank = True
    for line in lines:
        if not line:
            if not prev_blank:
                compact.append("")
            prev_blank = True
            continue
        compact.append(line)
        prev_blank = False
    return "\n".join(compact).strip()


def build_document_and_metadata(obj: Dict[str, Any], row_index: int) -> Optional[Tuple[List[str], Dict[str, Any]]]:
    title = clean_text(obj.get("title"))
    store = clean_text(obj.get("store"))
    main_category = clean_text(obj.get("main_category"))

    categories_raw = obj.get("categories")
    categories = normalize_list(categories_raw)
    categories_path = " > ".join(categories) if categories else ""

    average_rating = parse_float(obj.get("average_rating"), "average_rating", row_index)
    rating_number = parse_int(obj.get("rating_number"), "rating_number", row_index)
    price = parse_price(obj.get("price"), row_index)

    features = normalize_list(obj.get("features"))
    description = normalize_description(obj.get("description"))
    details_text = flatten_details(obj.get("details"))

    parent_asin = clean_text(obj.get("parent_asin"))
    if not parent_asin:
        seed = f"{title}:{row_index}"
        parent_asin = str(uuid.uuid5(uuid.NAMESPACE_URL, seed))

    sections: List[str] = []
    if title:
        sections.append(f"Title: {title}")
    if store:
        sections.append(f"Brand: {store}")
    if average_rating is not None or rating_number is not None:
        if average_rating is not None and rating_number is not None:
            sections.append(f"Average rating: {average_rating:.1f} ({rating_number} reviews)")
        elif average_rating is not None:
            sections.append(f"Average rating: {average_rating:.1f}")
        else:
            sections.append(f"Average rating: ({rating_number} reviews)")
    if price is not None:
        sections.append(f"Price: ${price:.2f}")
    if categories_path:
        sections.append(f"Categories: {categories_path}")
    if features:
        sections.append("Features:\n" + "\n".join(f"• {item}" for item in features))
    if description:
        sections.append(f"Description: {description}")
    if details_text:
        sections.append(f"Additional details: {details_text}")

    doc_text = "\n\n".join(sections).strip()
    if len(doc_text) < 50:
        return None

    metadata: Dict[str, Any] = {
        "parent_asin": parent_asin,
        "title": title,
        "main_category": main_category or None,
        "categories": categories if categories else None,
        "categories_path": categories_path or None,
        "store": store or None,
        "price": price,
        "average_rating": average_rating,
        "rating_number": rating_number,
        "source": "data.jsonl",
    }
    return sections, metadata


def chunk_sections(sections: List[str]) -> List[str]:
    if not sections:
        return []
    chunks: List[str] = []
    idx = 0
    carry = ""
    while idx < len(sections):
        parts: List[str] = []
        words = 0
        if carry:
            parts.append(carry)
            words += word_count(carry)
        while idx < len(sections):
            block = sections[idx]
            block_words = word_count(block)
            if parts and words + block_words > MAX_WORDS and words >= int(TARGET_WORDS * 0.6):
                break
            parts.append(block)
            words += block_words
            idx += 1
            if words >= TARGET_WORDS:
                break
        chunk = normalize_chunk_text("\n\n".join(parts))
        if chunk:
            chunks.append(chunk)
        if idx < len(sections):
            carry = last_words(chunk, OVERLAP_WORDS)
        else:
            carry = ""
    return [c for c in chunks if c]


def deterministic_chunk_id(parent_asin: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{parent_asin}:{chunk_index}"))


def ensure_collection(
    client: QdrantClient,
    collection: str,
    vector_size: int,
    recreate_collection: bool,
) -> bool:
    exists = False
    try:
        try:
            exists = client.collection_exists(collection)
        except Exception:
            try:
                client.get_collection(collection)
                exists = True
            except Exception:
                exists = False

        if recreate_collection and exists:
            client.delete_collection(collection_name=collection)
            exists = False

        if not exists:
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            logging.info("Created collection '%s' with vector size %s", collection, vector_size)
        else:
            logging.info("Using existing collection '%s'", collection)
        return True
    except Exception as exc:
        logging.error("Could not ensure collection '%s': %s", collection, exc)
        return False


def check_qdrant_connection(client: QdrantClient, qdrant_url: str) -> bool:
    try:
        client.get_collections()
        return True
    except Exception as exc:
        logging.error("Cannot connect to Qdrant at %s: %s", qdrant_url, exc)
        logging.error("Start Qdrant or set --qdrant-url/--qdrant-api-key correctly, then rerun.")
        return False


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def upsert_with_retry(client: QdrantClient, collection: str, points: List[PointStruct]) -> bool:
    for attempt in (1, 2):
        try:
            client.upsert(collection_name=collection, points=points, wait=False)
            return True
        except Exception as exc:
            if attempt == 1:
                logging.warning("Upsert batch failed, retrying once: %s", exc)
            else:
                logging.error("Upsert batch failed after retry: %s", exc)
    return False


def log_collection_summary(client: QdrantClient, collection: str, sample_limit: int) -> None:
    try:
        info = client.get_collection(collection_name=collection)
    except Exception as exc:
        logging.warning("Collection summary unavailable for '%s': %s", collection, exc)
        return

    status = getattr(info, "status", None)
    points_count = getattr(info, "points_count", None)
    indexed_vectors_count = getattr(info, "indexed_vectors_count", None)
    vectors_count = getattr(info, "vectors_count", None)
    logging.info(
        "Collection summary: name=%s status=%s points_count=%s indexed_vectors_count=%s vectors_count=%s",
        collection,
        status,
        points_count,
        indexed_vectors_count,
        vectors_count,
    )

    if sample_limit <= 0:
        return

    try:
        points, _ = client.scroll(
            collection_name=collection,
            limit=sample_limit,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:
        logging.warning("Could not fetch sample points for '%s': %s", collection, exc)
        return

    if not points:
        logging.info("No points available for examples in '%s'", collection)
        return

    logging.info("Sample points (up to %s):", sample_limit)
    for i, point in enumerate(points, start=1):
        payload = point.payload or {}
        title = to_text(payload.get("title"))
        parent_asin = to_text(payload.get("parent_asin"))
        categories_path = to_text(payload.get("categories_path"))
        chunk_text = normalize_chunk_text(to_text(payload.get("chunk_text")))
        chunk_preview = chunk_text[:180] + ("..." if len(chunk_text) > 180 else "")
        logging.info(
            "Example %s | id=%s | parent_asin=%s | chunk_index=%s | title=%r | price=%s | categories_path=%r | chunk_preview=%r",
            i,
            str(point.id),
            parent_asin,
            payload.get("chunk_index"),
            title,
            payload.get("price"),
            categories_path,
            chunk_preview,
        )


def main() -> int:
    args = parse_args()
    setup_logging()

    input_path = Path(args.input)
    if not input_path.exists():
        logging.error("Input file not found: %s", input_path)
        return 1

    device = resolve_device(args.device)
    logging.info(
        "Start: input=%s collection=%s device=%s qdrant_url=%s",
        input_path,
        args.collection,
        device,
        args.qdrant_url,
    )

    try:
        client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key)
    except Exception as exc:
        logging.error("Failed to initialize Qdrant client: %s", exc)
        return 1
    if not check_qdrant_connection(client, args.qdrant_url):
        return 1

    try:
        lines, encoding_used = read_jsonl_lines(input_path)
        logging.info("Loaded file with encoding=%s", encoding_used)
    except Exception as exc:
        logging.error("Failed to read input: %s", exc)
        return 1

    try:
        model = SentenceTransformer("BAAI/bge-m3", device=device)
    except Exception as exc:
        logging.error("Failed to load embedding model: %s", exc)
        return 1

    total_products = 0
    skipped_products = 0
    total_chunks = 0

    chunk_ids: List[str] = []
    chunk_texts: List[str] = []
    chunk_payloads: List[Dict[str, Any]] = []

    for row_index, line in enumerate(lines, start=1):
        if args.max_records is not None and total_products >= args.max_records:
            break
        if not line.strip():
            continue
        total_products += 1

        try:
            record = json.loads(line)
        except Exception as exc:
            skipped_products += 1
            logging.error("Row %s: JSON parse error: %s", row_index, exc)
            continue

        try:
            built = build_document_and_metadata(record, row_index)
            if not built:
                skipped_products += 1
                logging.warning("Row %s: skipped due to empty/short document", row_index)
                continue
            sections, base_meta = built
            chunks = chunk_sections(sections)
            if not chunks:
                skipped_products += 1
                logging.warning("Row %s: no chunks produced", row_index)
                continue

            title_for_meta = base_meta.get("title") or ""
            parent_asin = base_meta["parent_asin"]

            for chunk_index, chunk_text in enumerate(chunks):
                chunk_text = normalize_chunk_text(chunk_text)
                if not chunk_text:
                    continue
                payload = {
                    "parent_asin": parent_asin,
                    "title": title_for_meta,
                    "main_category": base_meta.get("main_category"),
                    "categories": base_meta.get("categories"),
                    "categories_path": base_meta.get("categories_path"),
                    "store": base_meta.get("store"),
                    "price": base_meta.get("price"),
                    "average_rating": base_meta.get("average_rating"),
                    "rating_number": base_meta.get("rating_number"),
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                    "source": "data.jsonl",
                }
                chunk_ids.append(deterministic_chunk_id(parent_asin, chunk_index))
                chunk_texts.append(chunk_text)
                chunk_payloads.append(payload)
                total_chunks += 1

        except Exception as exc:
            skipped_products += 1
            logging.error("Row %s: record processing error: %s", row_index, exc)
            continue

        if total_products % PROGRESS_EVERY == 0:
            logging.info(
                "Processed products=%s skipped=%s chunks=%s",
                total_products,
                skipped_products,
                total_chunks,
            )

    if not chunk_texts:
        logging.warning("No chunks to embed/upsert. total_products=%s skipped=%s", total_products, skipped_products)
        log_collection_summary(client, args.collection, args.summary_examples)
        return 0

    inserted_points = 0
    failed_batches = 0
    points_buffer: List[PointStruct] = []
    collection_ready = False

    total_embed_batches = math.ceil(len(chunk_texts) / args.batch_size)

    for batch_i, start in enumerate(range(0, len(chunk_texts), args.batch_size), start=1):
        end = min(start + args.batch_size, len(chunk_texts))
        text_batch = chunk_texts[start:end]

        vectors = model.encode(
            text_batch,
            batch_size=args.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = l2_normalize(vectors)

        if not collection_ready:
            vector_size = int(vectors.shape[1])
            if not ensure_collection(client, args.collection, vector_size, args.recreate_collection):
                return 1
            collection_ready = True

        logging.info("Embedding batch %s/%s (%s chunks)", batch_i, total_embed_batches, len(text_batch))

        for local_idx, vector in enumerate(vectors):
            global_idx = start + local_idx
            point = PointStruct(
                id=chunk_ids[global_idx],
                vector=vector.tolist(),
                payload=chunk_payloads[global_idx],
            )
            points_buffer.append(point)

            if len(points_buffer) >= args.upsert_batch:
                batch_points = points_buffer[: args.upsert_batch]
                points_buffer = points_buffer[args.upsert_batch :]
                ok = upsert_with_retry(client, args.collection, batch_points)
                if ok:
                    inserted_points += len(batch_points)
                else:
                    failed_batches += 1

    if points_buffer:
        ok = upsert_with_retry(client, args.collection, points_buffer)
        if ok:
            inserted_points += len(points_buffer)
        else:
            failed_batches += 1

    logging.info(
        "Done: total_products=%s skipped_products=%s total_chunks=%s inserted_points=%s failed_batches=%s",
        total_products,
        skipped_products,
        total_chunks,
        inserted_points,
        failed_batches,
    )
    log_collection_summary(client, args.collection, args.summary_examples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
