"""Stage one consistent repository state on disk, and prove from the staged files alone that it is consistent.

The tables are written first, the pages are rendered from the same tables, and ``meta.json`` records the hash
of every generated file. :func:`audit_tree` then reads the parquet files back from disk, checks every invariant
that ties them together, renders every page again and compares it byte for byte with the page on disk.
"""
import hashlib
import json
import os
import re
import shutil
from typing import Dict, List, NamedTuple, Set

from ditk import logging

from inf.fancaps.mal.audit import check_payloads
from inf.fancaps.mal.remote import same_content
from inf.fancaps.mal.safety import MAL_HOSTS, host_in, is_http_url
from inf.fancaps.mal.tables import cover_path, dump_json
from .render import RENDER_VERSION, render_site
from .tables import EVIDENCE, PIPELINE_VERSION, STATUS_ORDER, Store, Tables, summarize

FORMAT_VERSION = 1
#: Every Fancaps address in a page must be on the site itself; the verdicts come from another repository.
FANCAPS_HOSTS = ('fancaps.net', 'www.fancaps.net')
#: Top-level paths this module owns and rewrites on every snapshot; ``covers/`` is managed separately.
GENERATED_ROOTS = ('README.md', 'attention', 'movies', 'years', 'studios', 'movies.parquet', 'mal_anime.parquet',
                   'mal_episodes.parquet', 'meta.json')
STATE_FILES = ('movies.parquet', 'mal_anime.parquet', 'mal_episodes.parquet', 'meta.json')
_MAX_PROBLEMS = 40
_LINK_TARGET = re.compile(r'\]\(([^)\s]*)\)|(?:src|href)="([^"]*)"')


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
    """Write the generated files under ``tree`` and describe the commit they make."""
    tables = store.tables()
    clear_generated(tree)
    os.makedirs(tree, exist_ok=True)
    files = {os.path.basename(p): p for p in tables.write(tree).values()}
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
    keep = set()
    for path in {r['cover_path'] for r in tables.mal_anime if r['cover_path']}:
        if path in cover_files:
            files[path] = cover_files[path]
        elif path in remote_covers:
            keep.add(path)
        else:
            raise FileNotFoundError(f'cover {path} is referenced but exists neither locally nor in the repository')
    return Snapshot(files=files, keep=keep, tables=tables, meta=meta)


def drifted_pages(tables: Tables, render_meta: dict, remote_files: Dict[str, dict]) -> List[str]:
    """The pages on the hub that are not what ``tables`` render to now (an edit by hand, or a changed render)."""
    rendered = render_site(tables, render_meta)
    drift = []
    for path, text in rendered.items():
        data = text.encode('utf-8')
        local = dict(sha1=hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest(),
                     sha256=hashlib.sha256(data).hexdigest())
        if path not in remote_files or not same_content(local, remote_files[path]):
            drift.append(path)
    owned = {name for name in GENERATED_ROOTS if not name.endswith(('.parquet', '.json'))}
    drift += [p for p in remote_files if p.endswith('.md') and p not in rendered and p.split('/')[0] in owned]
    return sorted(drift)


def _walk_generated(tree: str) -> Dict[str, str]:
    found = {}
    for name in GENERATED_ROOTS:
        base = os.path.join(tree, name)
        if os.path.isfile(base):
            found[name] = base
        elif os.path.isdir(base):
            for root, _, names in os.walk(base):
                for n in names:
                    full = os.path.join(root, n)
                    found[os.path.relpath(full, tree).replace(os.sep, '/')] = full
    return found


def check_tables(tables: Tables) -> List[str]:
    """Invariants between the three tables."""
    problems: List[str] = []
    movies = {r['fancaps_movie_id']: r for r in tables.movies}
    anime = {r['mal_id']: r for r in tables.mal_anime}
    if len(movies) != len(tables.movies):
        problems.append('movies.parquet has duplicate fancaps_movie_id')
    if len(anime) != len(tables.mal_anime):
        problems.append('mal_anime.parquet has duplicate mal_id')
    if [r['fancaps_movie_id'] for r in tables.movies] != sorted(movies, reverse=True):
        problems.append('movies.parquet is not sorted by fancaps_movie_id, newest first')
    used: Set[int] = set()
    for mid, m in movies.items():
        if m['status'] not in STATUS_ORDER:
            problems.append(f'movie {mid}: unknown status {m["status"]}')
        if m['status'] == 'exact':
            if not m['mal_ids'] or m['evidence'] not in EVIDENCE:
                problems.append(f'movie {mid}: exact without entries or with evidence {m["evidence"]!r}')
        else:
            if m['mal_ids'] or m['evidence'] is not None:
                problems.append(f'movie {mid}: {m["status"]} but has entries or evidence')
            if not m['note']:
                problems.append(f'movie {mid}: {m["status"]} without a note')
        if m['status'] == 'not_on_mal' and m['candidate_mal_ids']:
            problems.append(f'movie {mid}: not on MAL but has candidates')
        if len(set(m['mal_ids'])) != len(m['mal_ids']) or set(m['mal_ids']) & set(m['candidate_mal_ids']):
            problems.append(f'movie {mid}: repeated or overlapping MAL ids')
        if (m['length'] is None) != (m['duration_ratio'] is None):
            problems.append(f'movie {mid}: length and duration_ratio disagree')
        for mal_id in list(m['mal_ids']) + list(m['candidate_mal_ids']):
            used.add(mal_id)
            if mal_id not in anime:
                problems.append(f'movie {mid}: MAL {mal_id} is not in mal_anime')
        if not is_http_url(m['fancaps_url']) or not host_in(m['fancaps_url'], FANCAPS_HOSTS):
            problems.append(f'movie {mid}: fancaps_url is not an address on fancaps.net')
    if used != set(anime):
        problems.append(f'mal_anime holds entries nobody references: {sorted(set(anime) - used)[:10]}, '
                        f'or misses referenced ones: {sorted(used - set(anime))[:10]}')
    keys = [(r['mal_anime_id'], r['mal_episode_id']) for r in tables.mal_episodes]
    if len(set(keys)) != len(keys):
        problems.append('mal_episodes.parquet has duplicate (mal_anime_id, mal_episode_id)')
    if {k for k, _ in keys} - set(anime):
        problems.append('mal_episodes of entries not in mal_anime')
    problems += check_payloads(tables)
    for r in tables.mal_anime:
        if not host_in(r['mal_url'], MAL_HOSTS):
            problems.append(f'MAL {r["mal_id"]}: mal_url is not on MyAnimeList')
        if r['cover_path'] is not None and r['cover_path'] != cover_path(r['mal_id']):
            problems.append(f'MAL {r["mal_id"]}: cover_path {r["cover_path"]} is not the canonical path')
        for s in r['studios'] or []:
            if not s['mal_id'] or not (s['name'] or '').strip() or not host_in(s['url'], MAL_HOSTS):
                problems.append(f'MAL {r["mal_id"]}: malformed studio {s}')
    for r in tables.mal_episodes:
        if r['url'] is not None and not host_in(r['url'], MAL_HOSTS):
            problems.append(f'MAL {r["mal_anime_id"]} episode {r["mal_episode_id"]}: url is not on MyAnimeList')
    return problems


def audit_tree(tree: str, available_covers: Set[str]) -> List[str]:
    """All problems of the staged repository state under ``tree`` (empty means consistent)."""
    try:
        with open(os.path.join(tree, 'meta.json'), 'r') as f:
            meta = json.load(f)
        tables = Tables.read(tree)
    except Exception as err:  # unreadable output is the worst kind of inconsistency
        return [f'cannot read the staged tables: {err!r}']
    problems = check_tables(tables)
    on_disk = _walk_generated(tree)
    actual_md = {p for p in on_disk if p.endswith('.md')}
    if meta['render'].get('render_version', 1) != RENDER_VERSION:
        logging.info('The pages of this commit are of another render version: they are not compared.')
    else:
        rendered = render_site(tables, meta['render'])
        if set(rendered) != actual_md:
            problems.append(f'markdown files differ: missing {sorted(set(rendered) - actual_md)[:5]}, '
                            f'unexpected {sorted(actual_md - set(rendered))[:5]}')
        for path in sorted(set(rendered) & actual_md):
            with open(on_disk[path], 'r', encoding='utf-8') as f:
                text = f.read()
            if text != rendered[path]:
                problems.append(f'{path} is not what the tables render to')
            for match in _LINK_TARGET.finditer(text):
                target = match.group(1) if match.group(1) is not None else match.group(2)
                if not re.match(r'^https?://', target):
                    problems.append(f'{path}: link target {target[:60]!r} is not an absolute http(s) URL')
                    break
            if len(problems) > _MAX_PROBLEMS:
                return problems
    if meta['counts'] != json.loads(json.dumps(summarize(tables))):
        problems.append('meta.json counts do not match the tables')
    listed = meta['files']
    generated = {p for p in on_disk if p != 'meta.json'}
    if set(listed) != generated:
        problems.append(f'meta.json lists different files than exist: {sorted(set(listed) ^ generated)[:5]}')
    for path in sorted(set(listed) & generated):
        if sha256_of(on_disk[path]) != listed[path]['sha256'] or os.path.getsize(on_disk[path]) != listed[path]['size']:
            problems.append(f'{path} does not match the hash in meta.json')
    for r in tables.mal_anime:
        path = r['cover_path']
        local = os.path.join(tree, *path.split('/')) if path else None
        if path and path not in available_covers and not os.path.exists(local):
            problems.append(f'MAL {r["mal_id"]}: cover {path} is nowhere')
        elif path and r['cover_sha256'] and os.path.exists(local) and sha256_of(local) != r['cover_sha256']:
            problems.append(f'MAL {r["mal_id"]}: cover hash differs from mal_anime.parquet')
    return problems[:_MAX_PROBLEMS]
