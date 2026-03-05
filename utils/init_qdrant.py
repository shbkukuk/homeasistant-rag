import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://qdrant:6333"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY", ""))
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION", "home_kitchen_products"))
    parser.add_argument("--input", default=os.getenv("QDRANT_INIT_INPUT", "data/data.jsonl"))
    parser.add_argument("--min-points", type=int, default=int(os.getenv("QDRANT_INIT_MIN_POINTS", "1")))
    parser.add_argument("--wait-timeout-sec", type=int, default=180)
    parser.add_argument("--wait-interval-sec", type=float, default=2.0)
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def wait_for_qdrant(client: QdrantClient, timeout_sec: int, interval_sec: float) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            client.get_collections()
            return True
        except Exception:
            time.sleep(interval_sec)
    return False


def collection_points_count(client: QdrantClient, collection: str) -> int:
    try:
        info = client.get_collection(collection_name=collection)
    except Exception:
        return 0
    points_count = getattr(info, "points_count", 0)
    return int(points_count or 0)


def main() -> int:
    args = parse_args()
    setup_logging()

    input_path = Path(args.input)
    if not input_path.exists():
        logging.error("Input file not found: %s", input_path)
        return 1

    client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key or None)
    logging.info("Waiting for Qdrant at %s", args.qdrant_url)
    if not wait_for_qdrant(client, args.wait_timeout_sec, args.wait_interval_sec):
        logging.error("Qdrant is not reachable within %s seconds", args.wait_timeout_sec)
        return 1

    existing_points = collection_points_count(client, args.collection)
    if existing_points >= args.min_points:
        logging.info(
            "Collection '%s' already initialized with %s points. Skipping bootstrap.",
            args.collection,
            existing_points,
        )
        return 0

    logging.info(
        "Collection '%s' has %s points. Running bootstrap with input=%s",
        args.collection,
        existing_points,
        input_path,
    )
    cmd = [
        sys.executable,
        "utils/prepare_dataset.py",
        "--input",
        str(input_path),
        "--collection",
        args.collection,
        "--qdrant-url",
        args.qdrant_url,
    ]
    if args.qdrant_api_key:
        cmd.extend(["--qdrant-api-key", args.qdrant_api_key])

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logging.error("Bootstrap failed with exit code %s", result.returncode)
        return result.returncode

    final_points = collection_points_count(client, args.collection)
    if final_points < args.min_points:
        logging.error("Bootstrap completed but points are still %s", final_points)
        return 1

    logging.info("Bootstrap completed. Collection '%s' now has %s points", args.collection, final_points)
    return 0


if __name__ == "__main__":
    sys.exit(main())
