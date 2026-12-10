"""Streaming portable atlas exchange for the operator CLI."""

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .atlas import PORTABLE_MODELS, portable_record
from .schema import Interpretation, Node
from .worker import canonical, digest

FORMAT = {"format": "neuralatlas-atlas-bundle", "version": 1}
NAMESPACES = tuple(PORTABLE_MODELS)
BUNDLE_MODELS = {**PORTABLE_MODELS, "node": Node, "interpretation": Interpretation}
MAX_LINE_BYTES = 1024 * 1024
PAGE_SIZE = 64


@dataclass(frozen=True)
class BundleSummary:
    sha256: str
    counts: dict[str, int]
    size_bytes: int


class BundleStream:
    def __init__(self, stream: BinaryIO, limit: int):
        self.stream = stream
        self.limit = limit
        self.checksum = hashlib.sha256()
        self.counts = dict.fromkeys(NAMESPACES, 0)
        self.size = 0

    def _count(self, line: bytes):
        self.size += len(line)
        if self.size > self.limit:
            raise ValueError("Bundle exceeds the configured storage budget")
        if len(line) > MAX_LINE_BYTES:
            raise ValueError("Bundle record exceeds the one MiB line limit")

    def write(self, payload: dict, *, footer=False):
        line = canonical(payload) + b"\n"
        self._count(line)
        self.stream.write(line)
        if not footer:
            self.checksum.update(line)

    def read(self):
        line = self.stream.readline(min(MAX_LINE_BYTES, self.limit - self.size) + 1)
        if not line:
            raise ValueError("Bundle ended without a complete footer")
        self._count(line)
        if not line.endswith(b"\n"):
            raise ValueError("Bundle contains an incomplete line")
        try:
            payload = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError("Invalid bundle JSON") from None
        return line, payload

    def footer(self):
        return {"end": {"counts": self.counts, "sha256": self.checksum.hexdigest()}}

    def summary(self):
        return BundleSummary(self.checksum.hexdigest(), self.counts.copy(), self.size)


def _read_bundle(raw: BinaryIO, limit: int, apply: Callable | None = None) -> BundleSummary:
    bundle = BundleStream(raw, limit)
    line, header = bundle.read()
    if header != FORMAT:
        raise ValueError("Unknown atlas bundle format or version")
    bundle.checksum.update(line)
    last_section, last_key = -1, ""
    while True:
        line, payload = bundle.read()
        if not isinstance(payload, dict):
            raise ValueError("Bundle rows must be JSON objects")
        if "end" in payload:
            if payload != bundle.footer() or raw.read(1):
                raise ValueError("Bundle checksum, counts, or end of file does not match")
            return bundle.summary()
        namespace = payload.get("kind")
        if set(payload) != {"kind", "record"} or namespace not in NAMESPACES:
            raise ValueError("Invalid bundle record envelope")
        try:
            item = BUNDLE_MODELS[namespace].model_validate(payload["record"])
        except (ValueError, RecursionError):
            raise ValueError(f"Invalid {namespace} record in bundle") from None
        section = NAMESPACES.index(namespace)
        edge = item.model_dump() if namespace == "edge" else None
        key = digest(edge) if edge is not None else item.id
        if section < last_section or (section == last_section and key <= last_key):
            raise ValueError("Bundle records are repeated or out of order")
        last_section, last_key = section, key
        bundle.checksum.update(line)
        bundle.counts[namespace] += 1
        if apply is not None:
            apply(namespace, item)


def export_bundle(atlas, path: Path) -> BundleSummary:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            bundle = BundleStream(stream, atlas.store.capacity)
            bundle.write(FORMAT)
            with atlas.graph.records(consistent=True, timeout=atlas.store.bulk_timeout) as tx:
                for namespace in NAMESPACES:
                    after = ""
                    while rows := tx.scan(namespace, after=after, limit=PAGE_SIZE):
                        for key, row in rows:
                            item = (
                                BUNDLE_MODELS[namespace].model_validate(row)
                                if namespace in {"node", "interpretation"}
                                else portable_record(namespace, key, row)
                            )
                            bundle.write(
                                {"kind": namespace, "record": item.model_dump(mode="json")}
                            )
                            bundle.counts[namespace] += 1
                        after = rows[-1][0]
            bundle.write(bundle.footer(), footer=True)
            stream.flush()
            os.fsync(stream.fileno())
        return bundle.summary()
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def import_bundle(atlas, path: Path) -> BundleSummary:
    if not path.is_file():
        raise ValueError("Atlas bundle must be a regular file")
    with path.open("rb") as stream:
        expected = _read_bundle(stream, atlas.store.capacity)
        atlas.store.audit("atlas_bundle_import", expected.sha256)
        stream.seek(0)
        with atlas.graph.records(write=True, timeout=atlas.store.bulk_timeout) as tx:
            actual = _read_bundle(
                stream,
                atlas.store.capacity,
                lambda namespace, item: atlas.import_record(tx, namespace, item),
            )
            if actual != expected:
                raise ValueError("Atlas bundle changed during the import")
    return expected
