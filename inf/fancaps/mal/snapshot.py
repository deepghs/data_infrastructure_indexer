"""Stage one consistent repository state on disk: parquet tables, markdown pages and ``meta.json``.

Nothing here reads a result twice: the tables are written first, the pages are rendered from the same
tables, and ``meta.json`` records the hash of every generated file, so :mod:`.audit` can later prove from the
files alone that they belong together.
"""
import hashlib
import os
import shutil
from typing import Dict, NamedTuple, Set

from .render import render_site, summarize
from .tables import PIPELINE_VERSION, Store, Tables, dump_json

FORMAT_VERSION = 1
#: Top-level paths this module owns and rewrites on every snapshot; ``covers/`` is managed separately.
GENERATED_ROOTS = ('README.md', 'attention', 'shows', 'bangumi.parquet', 'episodes.parquet', 'mal_anime.parquet',
                   'mal_episodes.parquet', 'meta.json')


class Snapshot(NamedTuple):
    files: Dict[str, str]  # repository path -> local file, everything that must exist in the commit
    keep: Set[str]  # covers that must exist in the commit and are already in the repository
    tables: Tables
    meta: dict


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def clear_generated(tree: str) -> None:
    for name in GENERATED_ROOTS:
        path = os.path.join(tree, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)


def build_snapshot(store: Store, tree: str, render_meta: dict, cover_files: Dict[str, str],
                   remote_covers: Set[str]) -> Snapshot:
    """Write the generated files under ``tree`` and describe the commit they make.

    ``render_meta`` holds what the pages print besides the tables (timestamp, source, repository);
    ``cover_files`` the covers on local disk, ``remote_covers`` those the repository already has.
    """
    tables = store.tables()
    clear_generated(tree)
    os.makedirs(tree, exist_ok=True)
    generated = {os.path.basename(p): p for p in tables.write(tree).values()}
    files = {name: path for name, path in generated.items()}
    for path, text in render_site(tables, render_meta).items():
        local = os.path.join(tree, *path.split('/'))
        os.makedirs(os.path.dirname(local), exist_ok=True)
        with open(local, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        files[path] = local
    meta = dict(
        format_version=FORMAT_VERSION, pipeline_version=PIPELINE_VERSION, render=render_meta,
        counts=summarize(tables),
        files={path: dict(sha256=sha256_of(local), size=os.path.getsize(local))
               for path, local in sorted(files.items())})
    dump_json(os.path.join(tree, 'meta.json'), meta)
    files['meta.json'] = os.path.join(tree, 'meta.json')
    wanted = {r['cover_path'] for r in tables.mal_anime if r['cover_path']}
    keep = set()
    for path in wanted:
        if path in cover_files:
            files[path] = cover_files[path]
        elif path in remote_covers:
            keep.add(path)
        else:
            raise FileNotFoundError(f'cover {path} is referenced but exists neither locally nor in the repository')
    return Snapshot(files=files, keep=keep, tables=tables, meta=meta)
