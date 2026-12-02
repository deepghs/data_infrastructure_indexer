"""The target dataset repository: what it holds, and atomic commits of the difference.

Every commit is one ``create_commit`` call that adds, replaces and deletes files together, built from the
difference between the staged state and what the repository holds, so a reader never sees a half state.
Remote files are compared by hash (git blob sha1, or the LFS sha256 for LFS files), which makes a commit
of a snapshot that mostly did not change cheap and keeps unchanged covers out of every request.
"""
import hashlib
import os
import time
from typing import Dict, Iterable, List, Optional, Set

from ditk import logging
from hfutils.operate import get_hf_client
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

from inf.utils.safe import _get_error_status_code, safe_hf_hub_download

#: Files the hub itself keeps in every dataset repository.
_HUB_OWNED = {'.gitattributes'}
#: Client errors that no retry fixes. Everything else (a gateway timeout, a rate limit, a head that moved
#: under us, a dropped connection) is retried after looking at what the repository holds now.
_FATAL_STATUS = {400, 401, 403, 404, 413, 422}
STATE_FILES = ('bangumi.parquet', 'episodes.parquet', 'mal_anime.parquet', 'mal_episodes.parquet', 'meta.json')


def file_hashes(path: str) -> Dict[str, str]:
    """``{'sha1': git blob sha1, 'sha256': content sha256}`` of a local file."""
    size = os.path.getsize(path)
    sha1, sha256 = hashlib.sha1(f'blob {size}\0'.encode()), hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            sha1.update(block)
            sha256.update(block)
    return dict(sha1=sha1.hexdigest(), sha256=sha256.hexdigest())


def same_content(local: Dict[str, str], remote: Dict[str, Optional[str]]) -> bool:
    if remote.get('sha256') and local['sha256'] == remote['sha256']:
        return True
    return bool(remote.get('sha1')) and local['sha1'] == remote['sha1']


class RemoteRepo:
    def __init__(self, repo_id: str, dry_run: bool = False):
        self.repo_id = repo_id
        self.dry_run = dry_run
        self.client = get_hf_client()
        self.files: Dict[str, Dict[str, Optional[str]]] = {}
        self.head: Optional[str] = None
        #: Seconds to wait for a commit to appear after the answer was lost (a 504 or a dropped connection);
        #: None sizes the wait by the commit, see :meth:`landing_seconds`.
        self.landing_wait: Optional[float] = None

    def ensure(self, private: bool = True) -> bool:
        """Create the repository when it does not exist yet (never in a dry run). Returns whether it exists."""
        if self.client.repo_exists(repo_id=self.repo_id, repo_type='dataset'):
            return True
        if self.dry_run:
            return False
        logging.info(f'Creating dataset repository {self.repo_id!r} ({"private" if private else "public"}).')
        self.client.create_repo(repo_id=self.repo_id, repo_type='dataset', private=private)
        return True

    def refresh(self) -> None:
        """Read the hashes of every file and the head commit, as one consistent snapshot.

        A commit can land between listing the files and reading the head, which would pair new files with the
        old head and make the next commit's parent stale, so the head is read before and after and the read is
        repeated until both agree.
        """
        self.files, self.head = {}, None
        try:
            for _ in range(4):
                head = self.client.dataset_info(self.repo_id).sha
                files = {}
                for item in self.client.list_repo_tree(self.repo_id, repo_type='dataset', recursive=True):
                    if not hasattr(item, 'blob_id'):  # a directory
                        continue
                    lfs = getattr(item, 'lfs', None)
                    files[item.path] = dict(sha1=item.blob_id, sha256=lfs.sha256 if lfs else None)
                self.files, self.head = files, head
                if self.client.dataset_info(self.repo_id).sha == head:
                    break
        except RepositoryNotFoundError:
            self.files, self.head = {}, None

    def paths(self, prefix: str = '') -> Set[str]:
        return {p for p in self.files if p.startswith(prefix)}

    def download_state(self, directory: str) -> bool:
        """Fetch the tables and ``meta.json`` of the head commit into ``directory``; False when there are none."""
        if not all(name in self.files for name in STATE_FILES):
            return False
        for name in STATE_FILES:
            try:
                safe_hf_hub_download(self.client, self.repo_id, name, repo_type='dataset', revision=self.head,
                                     local_dir=directory)
            except EntryNotFoundError:
                return False
        return True

    def plan(self, files: Dict[str, str], keep: Iterable[str]) -> dict:
        """What a commit of ``files`` (plus the remote paths in ``keep``) has to add, replace and delete."""
        keep = set(keep)
        changed, hashes = [], {}
        for path, local in files.items():
            hashes[path] = file_hashes(local)
            if path not in self.files or not same_content(hashes[path], self.files[path]):
                changed.append(path)
        final = set(files) | keep | _HUB_OWNED
        deleted = sorted(p for p in self.files if p not in final)
        return dict(changed=sorted(changed), deleted=deleted, hashes=hashes, keep=sorted(keep))

    def landing_seconds(self, plan: dict) -> float:
        """How long to wait for a commit: the hub needs about half a second per changed file (a commit of two
        thousand and seven hundred files took fifteen minutes), at least eight and at most thirty minutes."""
        if self.landing_wait is not None:
            return self.landing_wait
        return min(1800.0, max(480.0, 0.5 * (len(plan['changed']) + len(plan['deleted']))))

    def wait_for_landing(self, files: Dict[str, str], keep: Iterable[str], seconds: float,
                         interval: float = 30.0) -> Optional[dict]:
        """Poll the repository until it holds the staged state, for at most ``seconds``.

        Returns None once it does (the commit landed), else the plan still left to send. A request whose answer
        was lost is usually still being processed by the hub; sending it again meanwhile only adds load.
        """
        deadline = time.time() + seconds
        while True:
            try:
                self.refresh()
                plan = self.plan(files, keep)
                if not plan['changed'] and not plan['deleted']:
                    return None
            except Exception as err:  # an overloaded hub may fail the listing too; keep waiting
                logging.warning(f'Could not read the repository while waiting: {err!r}')
                plan = None
            if time.time() >= deadline:
                return plan if plan is not None else self.plan(files, keep)
            time.sleep(interval)

    def commit(self, files: Dict[str, str], plan: dict, message: str, attempts: int = 5) -> Optional[str]:
        """Commit a plan. Returns the commit id, or None when there was nothing to do (or a dry run).

        A request that fails may still have been carried out: a slow commit makes the gateway answer 504 while
        the hub goes on to finish it, and sending it again with the old parent then gets a 412. So after every
        failure the repository is read again and the plan recomputed; when nothing is left to do the commit
        had landed, otherwise the rest is sent on top of the head as it is now.
        """
        if not plan['changed'] and not plan['deleted']:
            return None
        if self.dry_run:
            logging.info(f'Dry run, would commit {len(plan["changed"])} changed and {len(plan["deleted"])} '
                         f'deleted files: {message}')
            return None
        for attempt in range(1, attempts + 1):
            operations: List = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=files[p])
                                for p in plan['changed']]
            operations += [CommitOperationDelete(path_in_repo=p) for p in plan['deleted']]
            try:
                info = self.client.create_commit(
                    repo_id=self.repo_id, repo_type='dataset', operations=operations, commit_message=message,
                    parent_commit=self.head)
            except Exception as err:
                status = _get_error_status_code(err)
                if attempt >= attempts or status in _FATAL_STATUS:
                    raise
                # an upload of one file failing happens before the commit is sent, so nothing can have landed
                answer_lost = status == 504 or (status is None and 'Error while uploading' not in str(err))
                if answer_lost:
                    # the answer was lost, the request is probably still being processed: wait for it to land
                    seconds = self.landing_seconds(plan)
                    logging.warning(f'Commit failed ({attempt}/{attempts}): {err!r}; waiting up to '
                                    f'{seconds:.0f}s for it to land')
                    remaining = self.wait_for_landing(files, plan['keep'], seconds)
                    if remaining is None:
                        logging.info('The failed commit had landed on the hub after all.')
                        return self.head
                    plan = remaining
                    continue
                wait = 30 * attempt
                logging.warning(f'Commit failed ({attempt}/{attempts}): {err!r}; looking at the repository in '
                                f'{wait}s before trying again')
                time.sleep(wait)
                try:
                    self.refresh()
                except Exception as refresh_err:  # the hub is struggling; the next attempt will tell
                    logging.warning(f'Could not read the repository: {refresh_err!r}')
                    continue
                plan = self.plan(files, plan['keep'])
                if not plan['changed'] and not plan['deleted']:
                    logging.info('The failed commit had landed on the hub after all.')
                    return self.head
                continue
            for p in plan['deleted']:
                self.files.pop(p, None)
            for p in plan['changed']:
                self.files[p] = dict(plan['hashes'][p])
            self.head = info.oid
            return info.oid
        raise AssertionError('unreachable')

    def verify(self, files: Dict[str, str], keep: Iterable[str]) -> List[str]:
        """Differences between the repository as the hub reports it now and the state that was committed."""
        self.refresh()
        plan = self.plan(files, keep)
        return ([f'differs on the hub: {p}' for p in plan['changed']]
                + [f'only on the hub: {p}' for p in plan['deleted']])
