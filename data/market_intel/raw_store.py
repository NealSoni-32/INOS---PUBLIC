"""Immutable raw storage (CEO directive 2026-09-03 §7; P1 remediation).

Raw source bytes are written once to ``<root>/raw/<source_id>/<key>.<ext>`` with
a sibling ``<key>.<ext>.meta.json`` carrying full retrieval lineage.

Immutability is judged on the **payload content digest**, not the raw download
bytes: NSE serves the SAME historical CSV inside a NON-deterministically
compressed zip (verified 2026-09-03 - two fetches minutes apart differ in the
container, byte-identical inside). Comparing the container would trip
``FileExistsError`` on a benign re-fetch and, worse, could hide a real revision
behind a re-compress. So:

  * ``content_sha256`` = sha256 of the single inner CSV for a zip, else of the
    bytes as-is. Idempotency and revision detection both key on this.
  * a re-fetch with the same ``content_sha256`` returns the stored meta
    unchanged (the first download's bytes are kept).
  * a different ``content_sha256`` for an existing key raises ``FileExistsError``
    - a genuine revised source file, to be investigated, never overwritten.
  * a zip that will not open raises ``ValueError`` at ingestion (truncated /
    corrupt download) - it is never stored.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from data.market_intel import PIPELINE_ROOT, code_version

DEFAULT_RAW_ROOT: Path = PIPELINE_ROOT / "raw"


@dataclass(frozen=True)
class RawMeta:
    source_id: str
    key: str                      # e.g. "20250602" (trading date) or "20260903T183000Z"
    url: str
    http_status: int
    retrieved_at: str             # ISO-8601 UTC, the moment bytes were received
    sha256: str                   # digest of the exact downloaded bytes (this container)
    n_bytes: int
    content_type: str
    code_version: str
    pit_class: str
    content_sha256: str = ""      # digest of the PAYLOAD (inner CSV for a zip) - the immutability key
    notes: str = ""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def content_sha256(ext: str, data: bytes) -> str:
    """Digest of the logical payload. For a zip that is the single inner file's
    bytes (sorted-concatenated if more than one); raises ``ValueError`` if the
    archive will not open (truncated / corrupt). For anything else it is the
    digest of ``data`` itself."""
    if ext == "zip":
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f"corrupt entry {bad!r} in zip")
            names = sorted(z.namelist())
            h = hashlib.sha256()
            for n in names:
                h.update(z.read(n))
            return h.hexdigest()
        except zipfile.BadZipFile as exc:
            raise ValueError(f"not a readable zip archive (truncated download?): {exc}") from exc
    return sha256_hex(data)


class RawStore:
    def __init__(self, root: Path | str = DEFAULT_RAW_ROOT):
        self.root = Path(root)

    def _paths(self, source_id: str, key: str, ext: str) -> tuple[Path, Path]:
        d = self.root / source_id
        base = d / f"{key}.{ext}"
        return base, base.with_suffix(base.suffix + ".meta.json")

    def exists(self, source_id: str, key: str, ext: str) -> bool:
        base, meta = self._paths(source_id, key, ext)
        return base.exists() and meta.exists()

    def put(
        self,
        *,
        source_id: str,
        key: str,
        ext: str,
        data: bytes,
        url: str,
        http_status: int,
        content_type: str,
        pit_class: str,
        retrieved_at: str | None = None,
        notes: str = "",
    ) -> RawMeta:
        """Write raw bytes + meta once. If the key already exists:
        - same payload content digest -> return the existing meta (idempotent
          re-fetch, even if the zip container bytes differ)
        - different payload digest     -> raise FileExistsError (revised source)
        A zip that will not open raises ValueError and is not stored.
        """
        base, meta_path = self._paths(source_id, key, ext)
        digest = sha256_hex(data)
        cdigest = content_sha256(ext, data)            # raises ValueError on a corrupt zip
        if base.exists():
            existing = base.read_bytes()
            if content_sha256(ext, existing) == cdigest:
                if meta_path.exists():
                    return RawMeta(**json.loads(meta_path.read_text()))
                return self._meta(source_id, key, url, http_status, retrieved_at,
                                  sha256_hex(existing), len(existing), content_type, pit_class, cdigest, notes)
            raise FileExistsError(
                f"raw {source_id}/{key}.{ext} already exists with a DIFFERENT payload "
                f"(stored content_sha256 {content_sha256(ext, existing)[:12]}, new {cdigest[:12]}). "
                "Raw source material is immutable; investigate a revised source file before overwriting."
            )
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_bytes(data)
        m = self._meta(source_id, key, url, http_status, retrieved_at, digest, len(data),
                       content_type, pit_class, cdigest, notes)
        meta_path.write_text(json.dumps(asdict(m), indent=2))
        return m

    @staticmethod
    def _meta(source_id, key, url, http_status, retrieved_at, digest, n_bytes,
              content_type, pit_class, cdigest, notes) -> RawMeta:
        return RawMeta(
            source_id=source_id, key=key, url=url, http_status=http_status,
            retrieved_at=retrieved_at or now_utc_iso(), sha256=digest, n_bytes=n_bytes,
            content_type=content_type, code_version=code_version(), pit_class=pit_class,
            content_sha256=cdigest, notes=notes,
        )

    def get(self, source_id: str, key: str, ext: str) -> tuple[bytes, RawMeta]:
        base, meta_path = self._paths(source_id, key, ext)
        if not base.exists() or not meta_path.exists():
            raise FileNotFoundError(f"no raw {source_id}/{key}.{ext} in {self.root}")
        data = base.read_bytes()
        meta = RawMeta(**json.loads(meta_path.read_text()))
        if sha256_hex(data) != meta.sha256:
            raise ValueError(
                f"raw {source_id}/{key}.{ext} on-disk sha256 does not match its .meta.json "
                f"(disk {sha256_hex(data)[:12]}, meta {meta.sha256[:12]}) - the raw file was tampered with."
            )
        if meta.content_sha256 and content_sha256(ext, data) != meta.content_sha256:
            raise ValueError(
                f"raw {source_id}/{key}.{ext} payload digest does not match its .meta.json "
                f"content_sha256 - the stored file was altered."
            )
        return data, meta

    def list_keys(self, source_id: str, ext: str) -> list[str]:
        d = self.root / source_id
        if not d.exists():
            return []
        return sorted(p.name[: -(len(ext) + 1)] for p in d.glob(f"*.{ext}") if not p.name.endswith(".meta.json"))
