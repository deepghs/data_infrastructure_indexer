"""Prove from the staged files alone that one commit is consistent with itself.

The parquet tables are read back from disk (not taken from memory), every invariant that ties the tables
together is checked, every markdown page is rendered again from those tables and compared byte for byte with
the page on disk, and the hash of every generated file is compared with ``meta.json``.
"""
import json
import os
import re
from collections import Counter
from typing import Dict, List, Set

from ditk import logging

from .render import RENDER_VERSION, render_site, summarize
from .safety import MAL_HOSTS, host_in, is_http_url
from .snapshot import GENERATED_ROOTS, sha256_of
from .tables import EPISODE_STATUSES, EVIDENCE, STATUS_ORDER, Tables, cover_path, show_status

_MAX_PROBLEMS = 40
_LINK_TARGET = re.compile(r'\]\(([^)\s]*)\)|(?:src|href)="([^"]*)"')


def _walk_generated(tree: str) -> Dict[str, str]:
    """``{repository path: local file}`` of every generated file present under ``tree``, covers excluded."""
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
    """Invariants between the four tables."""
    problems: List[str] = []
    bangumi = {r['fancaps_bangumi_id']: r for r in tables.bangumi}
    anime = {r['mal_id']: r for r in tables.mal_anime}
    if len(bangumi) != len(tables.bangumi):
        problems.append('bangumi.parquet has duplicate fancaps_bangumi_id')
    if len(anime) != len(tables.mal_anime):
        problems.append('mal_anime.parquet has duplicate mal_id')
    if [r['fancaps_bangumi_id'] for r in tables.bangumi] != sorted(bangumi, reverse=True):
        problems.append('bangumi.parquet is not sorted by fancaps_bangumi_id, newest first')
    episodes_of: Dict[int, List[dict]] = {}
    seen_ids: Set[int] = set()
    for e in tables.episodes:
        if e['fancaps_episode_id'] in seen_ids:
            problems.append(f'episode {e["fancaps_episode_id"]} appears twice')
        seen_ids.add(e['fancaps_episode_id'])
        episodes_of.setdefault(e['fancaps_bangumi_id'], []).append(e)
    for bid in episodes_of:
        if bid not in bangumi:
            problems.append(f'episodes of show {bid} have no bangumi row')
    used_anime: Set[int] = set()
    for bid, b in bangumi.items():
        rows = episodes_of.get(bid, [])
        if [r['position'] for r in rows] != list(range(1, len(rows) + 1)):
            problems.append(f'show {bid}: episode positions are not 1..{len(rows)} in order')
        if b['fancaps_episode_count'] != len(rows):
            problems.append(f'show {bid}: fancaps_episode_count {b["fancaps_episode_count"]} != {len(rows)} rows')
        if rows and b['fancaps_latest_episode_id'] != max(r['fancaps_episode_id'] for r in rows):
            problems.append(f'show {bid}: fancaps_latest_episode_id is not the largest episode id')
        if b['fancaps_image_count'] != sum(r['image_count'] or 0 for r in rows):
            problems.append(f'show {bid}: fancaps_image_count does not add up')
        counts = Counter(r['status'] for r in rows)
        for key, status in (('exact_episodes', 'exact'), ('unresolved_episodes', 'unresolved'),
                            ('not_on_mal_episodes', 'not_on_mal')):
            if b[key] != counts.get(status, 0):
                problems.append(f'show {bid}: {key} {b[key]} != {counts.get(status, 0)} episode rows')
        if b['status'] not in STATUS_ORDER or rows and b['status'] != show_status(r['status'] for r in rows):
            problems.append(f'show {bid}: status {b["status"]} does not follow from its episodes')
        proven: Set[int] = set()
        for r in rows:
            pairs = r['mal_pairs']
            if r['status'] not in EPISODE_STATUSES:
                problems.append(f'episode {r["fancaps_episode_id"]}: unknown status {r["status"]}')
            if r['status'] == 'exact':
                if not pairs:
                    problems.append(f'episode {r["fancaps_episode_id"]}: exact without a pair')
                if r['evidence'] not in EVIDENCE:
                    problems.append(f'episode {r["fancaps_episode_id"]}: exact with evidence {r["evidence"]!r}')
            else:
                if pairs:
                    problems.append(f'episode {r["fancaps_episode_id"]}: {r["status"]} but has pairs')
                if r['evidence'] is not None:
                    problems.append(f'episode {r["fancaps_episode_id"]}: {r["status"]} but has evidence')
            if r['status'] == 'unresolved' and not r['note']:
                problems.append(f'episode {r["fancaps_episode_id"]}: unresolved without a note')
            for p in pairs:
                used_anime.add(p['anime_id'])
                if p['anime_id'] not in anime:
                    problems.append(f'episode {r["fancaps_episode_id"]}: MAL {p["anime_id"]} is not in mal_anime')
                # MyAnimeList itself numbers a prologue 0 now and then (Sankarea OVA), never below
                if p['episode_id'] is not None and p['episode_id'] < 0:
                    problems.append(f'episode {r["fancaps_episode_id"]}: MAL episode {p["episode_id"]} < 0')
                if r['status'] == 'exact':
                    proven.add(p['anime_id'])
        if set(b['mal_ids']) != proven or len(set(b['mal_ids'])) != len(b['mal_ids']):
            problems.append(f'show {bid}: mal_ids {b["mal_ids"]} are not the entries of its exact episodes '
                            f'{sorted(proven)}')
        if set(b['mal_ids']) & set(b['candidate_mal_ids']):
            problems.append(f'show {bid}: an entry is both matched and a candidate')
        for mal_id in list(b['mal_ids']) + list(b['candidate_mal_ids']):
            used_anime.add(mal_id)
            if mal_id not in anime:
                problems.append(f'show {bid}: MAL {mal_id} is not in mal_anime')
    if used_anime != set(anime):
        problems.append(f'mal_anime holds entries nobody references: {sorted(set(anime) - used_anime)[:10]}, '
                        f'or misses referenced ones: {sorted(used_anime - set(anime))[:10]}')
    mal_ep_keys = [(r['mal_anime_id'], r['mal_episode_id']) for r in tables.mal_episodes]
    if len(set(mal_ep_keys)) != len(mal_ep_keys):
        problems.append('mal_episodes.parquet has duplicate (mal_anime_id, mal_episode_id)')
    problems += check_payloads(tables)
    stray = {k for k, _ in mal_ep_keys} - set(anime)
    if stray:
        problems.append(f'mal_episodes of entries not in mal_anime: {sorted(stray)[:10]}')
    # every URL ends up in a published page: Fancaps ones must be http(s), MAL ones must be on MyAnimeList
    for b in tables.bangumi:
        if not is_http_url(b['fancaps_url']):
            problems.append(f'show {b["fancaps_bangumi_id"]}: fancaps_url is not an http(s) URL')
    for e in tables.episodes:
        if not is_http_url(e['fancaps_url']):
            problems.append(f'episode {e["fancaps_episode_id"]}: fancaps_url is not an http(s) URL')
    for r in tables.mal_anime:
        if not host_in(r['mal_url'], MAL_HOSTS):
            problems.append(f'MAL {r["mal_id"]}: mal_url is not on MyAnimeList')
    for r in tables.mal_anime:
        for s in r['studios'] or []:  # None is an entry written before the payload was kept, [] one without any
            if not s['mal_id'] or not s['mal_id'] > 0 or not (s['name'] or '').strip() \
                    or not host_in(s['url'], MAL_HOSTS):
                problems.append(f'MAL {r["mal_id"]}: malformed studio {s}')
    for r in tables.mal_episodes:
        if r['url'] is not None and not host_in(r['url'], MAL_HOSTS):
            problems.append(f'MAL {r["mal_anime_id"]} episode {r["mal_episode_id"]}: url is not on MyAnimeList')
    for r in tables.mal_anime:
        if r['cover_path'] is not None and r['cover_path'] != cover_path(r['mal_id']):
            problems.append(f'MAL {r["mal_id"]}: cover_path {r["cover_path"]} is not the canonical path')
    return problems


_TIME = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')


def check_payloads(tables: Tables) -> List[str]:
    """The payload kept with each entry and episode agrees with the typed columns and has a sampling time.

    Every typed column is derived from ``raw_json``; an entry without one is legacy (written before the payload
    was kept) and is refreshed on the next run, which is allowed, but a payload that disagrees with its row, or
    a row without a sampling time next to a payload, is not.
    """
    problems = []
    for r in tables.mal_anime:
        if r['raw_json'] is None:
            continue
        try:
            raw = json.loads(r['raw_json'])
        except ValueError:
            problems.append(f'MAL {r["mal_id"]}: raw_json is not JSON')
            continue
        for column, key in (('mal_id', 'mal_id'), ('title', 'title'), ('type', 'type'), ('episodes', 'episodes'),
                            ('score', 'score'), ('rank', 'rank'), ('members', 'members'), ('status', 'status'),
                            ('year', 'year'), ('synopsis', 'synopsis')):
            if raw.get(key) != r[column]:
                problems.append(f'MAL {r["mal_id"]}: {column} {r[column]!r} is not {raw.get(key)!r} of raw_json')
        if [s['mal_id'] for s in r['studios'] or []] != [s.get('mal_id') for s in raw.get('studios') or []]:
            problems.append(f'MAL {r["mal_id"]}: studios do not match raw_json')
        if not _TIME.match(r['fetched_at'] or ''):
            problems.append(f'MAL {r["mal_id"]}: fetched_at {r["fetched_at"]!r} is not a UTC time')
        if r['episodes_fetched_at'] is not None and not _TIME.match(r['episodes_fetched_at']):
            problems.append(f'MAL {r["mal_id"]}: episodes_fetched_at {r["episodes_fetched_at"]!r} is not a UTC time')
    for r in tables.mal_episodes:
        if r['raw_json'] is None:
            continue
        try:
            raw = json.loads(r['raw_json'])
        except ValueError:
            problems.append(f'MAL {r["mal_anime_id"]} episode {r["mal_episode_id"]}: raw_json is not JSON')
            continue
        if raw.get('mal_id') != r['mal_episode_id'] or raw.get('title') != r['title']:
            problems.append(f'MAL {r["mal_anime_id"]} episode {r["mal_episode_id"]}: does not match its raw_json')
        if not _TIME.match(r['fetched_at'] or ''):
            problems.append(f'MAL {r["mal_anime_id"]} episode {r["mal_episode_id"]}: fetched_at is not a UTC time')
    return problems


def audit_tree(tree: str, available_covers: Set[str]) -> List[str]:
    """All problems of the staged repository state under ``tree`` (empty means consistent).

    ``available_covers`` are the cover paths present in the commit besides the files on disk, i.e. covers
    the repository already holds.
    """
    problems: List[str] = []
    try:
        with open(os.path.join(tree, 'meta.json'), 'r') as f:
            meta = json.load(f)
        tables = Tables.read(tree)
    except Exception as err:  # unreadable output is the worst kind of inconsistency
        return [f'cannot read the staged tables: {err!r}']
    problems += check_tables(tables)
    on_disk = _walk_generated(tree)
    actual_md = {p for p in on_disk if p.endswith('.md')}
    if meta['render'].get('render_version', 1) != RENDER_VERSION:
        # pages of an older shape cannot be reproduced by this code; the tables are the resume state, and the next
        # run rewrites the pages
        logging.info(f'The pages of this commit are render version {meta["render"].get("render_version", 1)}, '
                     f'not {RENDER_VERSION}: tables, hashes and covers are checked, pages are not compared.')
    else:
        rendered = render_site(tables, meta['render'])
        expected_md = set(rendered)
        if expected_md != actual_md:
            problems.append(f'markdown files differ: missing {sorted(expected_md - actual_md)[:5]}, '
                            f'unexpected {sorted(actual_md - expected_md)[:5]}')
        for path in sorted(expected_md & actual_md):
            with open(on_disk[path], 'r', encoding='utf-8') as f:
                text = f.read()
            if text != rendered[path]:
                problems.append(f'{path} is not what the tables render to')
            # the hub resolves no relative link and no image relative to the file, so none may appear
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
        problems.append(f'meta.json lists different files than exist: '
                        f'{sorted(set(listed) ^ generated)[:5]}')
    for path in sorted(set(listed) & generated):
        if sha256_of(on_disk[path]) != listed[path]['sha256'] or os.path.getsize(on_disk[path]) != listed[path]['size']:
            problems.append(f'{path} does not match the hash in meta.json')
    for r in tables.mal_anime:
        path = r['cover_path']
        if path and path not in available_covers and not os.path.exists(os.path.join(tree, *path.split('/'))):
            problems.append(f'MAL {r["mal_id"]}: cover {path} is nowhere')
        elif path and r['cover_sha256'] and os.path.exists(os.path.join(tree, *path.split('/'))):
            if sha256_of(os.path.join(tree, *path.split('/'))) != r['cover_sha256']:
                problems.append(f'MAL {r["mal_id"]}: cover hash differs from mal_anime.parquet')
    return problems[:_MAX_PROBLEMS]
