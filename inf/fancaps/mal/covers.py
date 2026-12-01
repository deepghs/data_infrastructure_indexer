"""MAL cover images, downloaded once and committed next to the tables so the pages never hot-link a CDN."""
import hashlib
import io
import os
import threading
from typing import Dict, Optional, Set, Tuple

from ditk import logging
from PIL import Image

from .net import COUNTERS, RateLimiter, USER_AGENT, request
from .safety import MAL_CDN_HOSTS, MAX_COVER_BYTES, MAX_COVER_PIXELS, host_in, read_limited
from .tables import cover_path

#: Covers come as 225x318 JPEG of about 65 KB; re-encoding at this quality brings them to about 20 KB.
_QUALITY = 85
_MAX_WIDTH = 225


class CoverStore:
    """Covers on disk under ``directory`` plus the set of cover paths the repository already has."""

    def __init__(self, directory: str, remote_paths: Set[str]):
        self.directory = directory
        self.remote_paths = set(remote_paths)
        self._limiter = RateLimiter(4.0)
        self._lock = threading.Lock()
        self._failed: Dict[int, str] = {}

    def local_path(self, rel: str) -> str:
        return os.path.join(self.directory, *rel.split('/'))

    def present(self, rel: str) -> bool:
        return rel in self.remote_paths or os.path.exists(self.local_path(rel))

    def ensure(self, mal_id: int, source_url: Optional[str]) -> Optional[Tuple[str, Optional[str]]]:
        """``(path, sha256)`` of the cover, downloading it when neither disk nor repository has it.

        ``sha256`` is None for a cover that is only known to exist in the repository. Returns None when
        the entry has no cover or the download failed (the next run tries again).
        """
        rel = cover_path(mal_id)
        if rel in self.remote_paths:
            return rel, None
        local = self.local_path(rel)
        if os.path.exists(local):
            with open(local, 'rb') as f:
                return rel, hashlib.sha256(f.read()).hexdigest()
        if not source_url:
            return None
        if not source_url.startswith('https://') or not host_in(source_url, MAL_CDN_HOSTS):
            logging.warning(f'Cover of MAL {mal_id} refused, not on the MAL image host: {source_url[:80]!r}')
            return None
        with self._lock:
            if mal_id in self._failed:
                return None
        try:
            r = request('GET', source_url, self._limiter, tries=4, timeout=30, stream=True, allow_redirects=False,
                        headers={'User-Agent': USER_AGENT})
            with r:
                if r.status_code != 200:
                    raise RuntimeError(f'http {r.status_code}')
                raw = read_limited(r, MAX_COVER_BYTES)
            if raw is None:
                raise RuntimeError(f'longer than {MAX_COVER_BYTES} bytes')
            image = Image.open(io.BytesIO(raw))  # lazy: only the header is read here
            if image.width * image.height > MAX_COVER_PIXELS:
                raise RuntimeError(f'{image.width}x{image.height} pixels is too many')
            image = image.convert('RGB')
            if image.width > _MAX_WIDTH:
                image = image.resize((_MAX_WIDTH, round(image.height * _MAX_WIDTH / image.width)), Image.LANCZOS)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            buffer = io.BytesIO()
            image.save(buffer, 'JPEG', quality=_QUALITY, optimize=True)
            data = buffer.getvalue()
            tmp = f'{local}.part'
            with open(tmp, 'wb') as f:
                f.write(data)
            os.replace(tmp, local)
            COUNTERS.bump('covers_downloaded')
            return rel, hashlib.sha256(data).hexdigest()
        except Exception as err:  # a missing cover must never fail a show
            with self._lock:
                self._failed[mal_id] = repr(err)[:100]
            COUNTERS.bump('covers_failed')
            logging.warning(f'Cover of MAL {mal_id} could not be fetched: {err!r}')
            return None

    def local_files(self) -> Dict[str, str]:
        """``{repository path: local file}`` of every cover downloaded in this run."""
        found = {}
        for root, _, names in os.walk(os.path.join(self.directory, 'covers')):
            for name in names:
                if name.endswith('.jpg'):
                    full = os.path.join(root, name)
                    found[os.path.relpath(full, self.directory).replace(os.sep, '/')] = full
        return found
