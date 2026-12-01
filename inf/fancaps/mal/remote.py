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

from inf.utils.safe import _is_retryable_upload_error, safe_hf_hub_download

#: Files the hub itself keeps in every dataset repository.
_HUB_OWNED = {'.gitattributes'}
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
        """Read the hashes of every file and the head commit."""
        self.files, self.head = {}, None
        try:
            self.head = self.client.dataset_info(self.repo_id).sha
            for item in self.client.list_repo_tree(self.repo_id, repo_type='dataset', recursive=True):
                if not hasattr(item, 'blob_id'):  # a directory
                    continue
                lfs = getattr(item, 'lfs', None)
                self.files[item.path] = dict(sha1=item.blob_id, sha256=lfs.sha256 if lfs else None)
        except RepositoryNotFoundError:
            pass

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
        return dict(changed=sorted(changed), deleted=deleted, hashes=hashes)

    def commit(self, files: Dict[str, str], plan: dict, message: str, attempts: int = 4) -> Optional[str]:
        """Commit a plan. Returns the new commit id, or None when there was nothing to do (or a dry run)."""
        if not plan['changed'] and not plan['deleted']:
            return None
        if self.dry_run:
            logging.info(f'Dry run, would commit {len(plan["changed"])} changed and {len(plan["deleted"])} '
                         f'deleted files: {message}')
            return None
        operations: List = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=files[p]) for p in plan['changed']]
        operations += [CommitOperationDelete(path_in_repo=p) for p in plan['deleted']]
        for attempt in range(1, attempts + 1):
            try:
                info = self.client.create_commit(
                    repo_id=self.repo_id, repo_type='dataset', operations=operations, commit_message=message,
                    parent_commit=self.head)
                break
            except Exception as err:
                if attempt >= attempts or not _is_retryable_upload_error(err):
                    raise
                logging.warning(f'Commit failed ({attempt}/{attempts}): {err!r}; retry in {10 * attempt}s')
                time.sleep(10 * attempt)
        for p in plan['deleted']:
            self.files.pop(p, None)
        for p in plan['changed']:
            self.files[p] = dict(plan['hashes'][p])
        self.head = info.oid
        return info.oid

    def verify(self, files: Dict[str, str], keep: Iterable[str]) -> List[str]:
        """Differences between the repository as the hub reports it now and the state that was committed."""
        self.refresh()
        plan = self.plan(files, keep)
        return ([f'differs on the hub: {p}' for p in plan['changed']]
                + [f'only on the hub: {p}' for p in plan['deleted']])
