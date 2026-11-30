"""Content-addressed, write-once artifact store (``runs/<id>/artifacts/<sha[:2]>/<sha>``)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


class ArtifactStore:
    def __init__(self, run_dir: str | os.PathLike):
        self.root = Path(run_dir) / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, sha: str) -> Path:
        return self.root / sha[:2] / sha

    def put_bytes(self, data: bytes) -> str:
        sha = hashlib.sha256(data).hexdigest()
        p = self._path(sha)
        if p.exists():
            return sha
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)  # atomic; identical content if raced
            os.chmod(p, 0o444)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return sha

    def put_text(self, text: str) -> str:
        return self.put_bytes(text.encode("utf-8"))

    def put_json(self, obj: Any) -> str:
        return self.put_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1))

    def get_bytes(self, sha: str) -> bytes:
        data = self._path(sha).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise IOError(f"artifact {sha} is corrupted")
        return data

    def get_text(self, sha: str) -> str:
        return self.get_bytes(sha).decode("utf-8")

    def get_json(self, sha: str) -> Any:
        return json.loads(self.get_text(sha))

    def exists(self, sha: str) -> bool:
        return self._path(sha).exists()

    def path(self, sha: str) -> Path:
        return self._path(sha)
