#!/usr/bin/env python3
"""
GraphRAG CLI
Command-line interface for the Multimodal GraphRAG engine.
"""

import asyncio
import argparse
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

from dotenv import load_dotenv

load_dotenv()

from graphrag_engine import MultimodalGraphRAGEngine


async def _ingest(engine, files):
    return await engine.ingest_files(files)


async def _query(engine, question, mode):
    return await engine.query(question, mode=mode)


async def _stats(engine):
    return await engine.get_stats()


def main():
    parser = argparse.ArgumentParser(description="GraphRAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_p = subparsers.add_parser("ingest", help="Ingest documents")
    ingest_p.add_argument("files", nargs="+", help="Files to ingest")
    ingest_p.add_argument(
        "--working-dir", default="./lightrag_working", help="Working directory"
    )
    ingest_p.add_argument(
        "--enable-mineru",
        action="store_true",
        help="Enable MinerU parser for multimodal PDF processing",
    )

    # Query command
    query_p = subparsers.add_parser("query", help="Query the knowledge graph")
    query_p.add_argument("query", help="Query text")
    query_p.add_argument(
        "--mode",
        choices=["naive", "local", "global", "hybrid", "mix"],
        default="hybrid",
        help="Query mode",
    )
    query_p.add_argument(
        "--working-dir", default="./lightrag_working", help="Working directory"
    )

    # Stats command
    stats_p = subparsers.add_parser("stats", help="Show graph statistics")
    stats_p.add_argument(
        "--working-dir", default="./lightrag_working", help="Working directory"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    engine = MultimodalGraphRAGEngine(
        working_dir=args.working_dir,
        enable_mineru=getattr(args, "enable_mineru", False),
    )

    if args.command == "ingest":
        print(f"Ingesting {len(args.files)} files...")
        results = asyncio.run(_ingest(engine, args.files))

        successful = sum(1 for r in results if r["status"] == "success")
        failed = len(results) - successful

        print(f"\nIngestion completed:")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")

        for r in results:
            status = "OK" if r["status"] == "success" else "FAIL"
            method = r.get("method", "")
            print(f"  [{status}] {r.get('file_path', 'unknown')} ({method})")
            if r["status"] == "error":
                print(f"      Error: {r.get('error', 'unknown error')}")

    elif args.command == "query":
        print(f"Querying: {args.query}")
        print(f"Mode: {args.mode}")

        result = asyncio.run(_query(engine, args.query, args.mode))

        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print("\n" + "=" * 60)
            print("RESPONSE:")
            print("=" * 60)
            print(result.get("response", "(no response)"))

    elif args.command == "stats":
        stats = asyncio.run(_stats(engine))
        print(json.dumps(stats, indent=2))

    asyncio.run(engine.finalize())


if __name__ == "__main__":
    main()
