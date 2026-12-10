"""Operator CLI. Approval is deliberately outside the MCP surface."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .bundle import export_bundle, import_bundle
from .config import Settings, read_json
from .mcp_server import create_server
from .schema import Snapshot
from .service import Service
from .worker import canonical


def main():
    parser = argparse.ArgumentParser(prog="neuralatlas")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="Run the local stdio MCP server")
    commands.add_parser("hardware", help="Report hardware and configured budgets")
    for action in ("show-plan", "approve"):
        command = commands.add_parser(action)
        command.add_argument("id")
        if action == "approve":
            command.add_argument(
                "--yes",
                action="store_true",
                required=True,
                help="Approve the exact plan after reviewing show-plan",
            )
    for action, description in (
        ("export", "Write a bounded JSON snapshot"),
        ("import", "Read a bounded JSON snapshot"),
        ("export-bundle", "Stream the portable atlas to a JSON Lines file"),
        ("import-bundle", "Validate and transactionally import a portable atlas bundle"),
    ):
        command = commands.add_parser(action, help=description)
        command.add_argument("path", type=Path)
    args = parser.parse_args()
    service = None
    try:
        service = Service(Settings.load())
        if args.command == "serve":
            create_server(service).run(transport="stdio")
        elif args.command == "hardware":
            print(json.dumps(asyncio.run(service.hardware()), indent=2))
        elif args.command == "show-plan":
            print(service.store.plan(args.id).model_dump_json(indent=2))
        elif args.command == "approve":
            service.store.approve(args.id)
            print(f"Approved {args.id} for one execution within 15 minutes.")
        elif args.command == "export":
            data = canonical(service.atlas.snapshot().model_dump(mode="json"))
            if len(data) > 1024 * 1024:
                raise ValueError("Snapshot exceeds the one MiB portable limit")
            with args.path.open("xb") as file:
                file.write(data)
        elif args.command == "import":
            service.atlas.import_snapshot(
                Snapshot.model_validate(read_json(args.path, 1024 * 1024))
            )
        elif args.command in {"export-bundle", "import-bundle"}:
            operation = export_bundle if args.command == "export-bundle" else import_bundle
            summary = operation(service.atlas, args.path)
            print(json.dumps(asdict(summary), sort_keys=True))
    except (ValueError, OSError) as exc:
        print(f"NeuralAtlas: {exc}", file=sys.stderr)
        return 2
    finally:
        if service:
            service.close()
    return 0
