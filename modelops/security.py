"""Local role-token authentication. Never serialize role tokens in API responses."""

from pathlib import Path
import hashlib
import hmac
import json
import os
import secrets
import time
from threading import Lock

ROLES = ("admin", "engineer", "reviewer", "viewer", "predictor")


def local_tokens(root: Path) -> dict[str, str]:
    path = root / "local-access.json"
    if not path.exists():
        data = {role: secrets.token_urlsafe(36) for role in ROLES}
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            pass
    if os.name != "nt":
        os.chmod(path, 0o600)
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or set(data) != set(ROLES)
        or any(not isinstance(v, str) or len(v) < 32 for v in data.values())
    ):
        raise RuntimeError("Invalid local access configuration")
    return data


class Auth:
    def __init__(self, root: Path):
        self.digests = {role: hashlib.sha256(token.encode()).digest() for role, token in local_tokens(root).items()}
        self.rates = {}
        self.lock = Lock()

    def authenticate(self, token: str) -> str | None:
        if len(token) > 256:
            return None
        digest = hashlib.sha256(token.encode()).digest()
        return next((role for role, expected in self.digests.items() if hmac.compare_digest(digest, expected)), None)

    def permit(self, bucket: str, limit: int = 240) -> bool:
        stamp = int(time.monotonic() // 60)
        with self.lock:
            if len(self.rates) > 1024:
                self.rates = {k: v for k, v in self.rates.items() if v[0] == stamp}
            old, n = self.rates.get(bucket, (stamp, 0))
            n = n + 1 if old == stamp else 1
            self.rates[bucket] = (stamp, n)
            return n <= limit


class RuntimeLock:
    """Hold an OS advisory lock for exactly one API process per runtime."""

    def __init__(self, root: Path):
        self.path = root / "runtime.lock"
        self.file = open(self.path, "a+b")
        self.file.seek(0, os.SEEK_END)
        if self.file.tell() == 0:
            self.file.write(b"\0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise RuntimeError("Another ModelOps Studio API process owns this runtime directory") from exc

    def close(self):
        if self.file.closed:
            return
        try:
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        finally:
            self.file.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
