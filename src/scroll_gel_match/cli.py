"""Command-line interface for demo, benchmark, fault-replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import GalleryMatchPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scroll_gel_match",
        description="Museum scroll and rubbing vitrine silica-gel grade matching CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser("demo", help="Run end-to-end demo with five-mode parity check")
    demo_parser.add_argument("--db", default=":memory:", help="Optional SQLite database path")

    bench_parser = subparsers.add_parser("bench", help="Run O(N) throughput, P95 latency, and tracemalloc benchmark")
    bench_parser.add_argument("--cases", type=int, default=300, help="Number of vitrine cases to simulate")
    bench_parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size for reduction")

    fault_parser = subparsers.add_parser("fault-replay", help="Replay seal leakage, sentinel, idempotency, and rollback faults")
    fault_parser.add_argument("--db", default=":memory:", help="Optional SQLite database path")

    serve_parser = subparsers.add_parser("serve", help="Start the stdlib HTTP JSON API server")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_parser.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve_parser.add_argument(
        "--db",
        default=os.environ.get("SCROLL_GEL_DB_PATH", ":memory:"),
        help="SQLite database path (default: SCROLL_GEL_DB_PATH or :memory:)",
    )
    return parser


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipeline = GalleryMatchPipeline(db_path=args.db)
        try:
            result = pipeline.run_demo_scenario()
            _print_json(result)
            return 0 if result["five_mode_parity"]["all_passed"] else 1
        finally:
            pipeline.close()

    if args.command == "bench":
        pipeline = GalleryMatchPipeline(db_path=":memory:")
        try:
            report = pipeline.run_benchmark(num_cases=args.cases, batch_size=args.batch_size)
            _print_json(report.to_dict())
            return 0 if report.parity_verified else 1
        finally:
            pipeline.close()

    if args.command == "fault-replay":
        pipeline = GalleryMatchPipeline(db_path=args.db)
        try:
            result = pipeline.run_fault_replay_scenario()
            _print_json(result)
            ok = (
                result["idempotent_replay_detected"]
                and result["weights_restored_exactly"]
                and result["rare_song_silk_protected"]
            )
            return 0 if ok else 1
        finally:
            pipeline.close()

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "db": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
