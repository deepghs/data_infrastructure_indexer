"""Stage one consistent repository state on disk and prove it is consistent before it is sent.

A commit holds the table, the ledger that accounts for it (``meta.json``) and two files derived from them
(``movies.json`` and ``README.md``). Everything is written from one in-memory state; :func:`audit_tree` then
reads the staged files back, and only a tree that passes is committed.
"""
import hashlib
import json
import os
from typing import Dict, List

import pyarrow as pa

from .ledger import PIPELINE_VERSION, VERDICTS, length_class, summarize
from .table import check_table, read_table, row_counts, write_table

FORMAT_VERSION = 1
FILES = ('movies.parquet', 'movies.json', 'README.md', 'meta.json')


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def included(ledger: Dict[str, dict]) -> List[dict]:
    """``movies.json``: the movies that are in the table, with the MAL entries they were matched to."""
    out = []
    for key in sorted(ledger, key=int):
        e = ledger[key]
        if e['verdict'] == 'include':
            out.append(dict(id=int(key), title=e['title'], url=e['url'], mal_ids=e['mal_ids'],
                            images=e.get('rows') or 0, length=length_class(e.get('ratio')), reason=e['reason']))
    return out


def render_readme(ledger: Dict[str, dict]) -> str:
    s = summarize(ledger)
    v = s['verdicts']
    lines = [
        '# Fancaps anime movies index',
        '',
        'Screenshots of the movies on [fancaps.net/movies](https://fancaps.net/movies/) that have an entry on '
        'MyAnimeList. The section is mostly live action; every movie is first matched to MyAnimeList and only '
        'the ones MyAnimeList knows are read. Any country and any style of animation counts, as long as '
        'MyAnimeList lists the work (Movie, OVA, ONA, Special and TV Special).',
        '',
        '## Files',
        '',
        '| File | Content |',
        '| --- | --- |',
        '| `movies.parquet` | One row per screenshot: `id`, `url` (the original), `thumbnail_url`, `movie_id`, '
        '`movie_name`, `movie_url`. Sorted by `id` descending. |',
        '| `movies.json` | The movies in the table with their MyAnimeList ids, screenshot counts and how the '
        'gallery length compares with the MyAnimeList length (`ok`, `short`, `long`). |',
        '| `meta.json` | The ledger: the verdict on **every** movie of the site, taken in or skipped, with '
        'the reason, the MyAnimeList ids and when it was decided. It is what makes a run incremental. |',
        '',
        'Image ids share their number space with the anime index (`deepghs/fancaps_index`) but name different '
        'files, so the two tables must not be merged. The `url` column points at the right place.',
        '',
        '## Status',
        '',
        '| | Movies |',
        '| --- | ---: |',
        f'| Decided so far | {s["movies"]} |',
        f'| Taken in (`include`) | {v["include"]} |',
        f'| Skipped, no MyAnimeList entry (`skip`) | {v["skip"]} |',
        f'| Not settled yet (`pending`) | {v["pending"]} |',
        f'| Screenshots in the table | {s["rows"]} |',
        '',
        'A skipped movie is not skipped for good: MyAnimeList is often late, so recent movies are decided '
        'again every week and older ones every few months. A taken-in movie whose gallery grew is read again.',
        '',
    ]
    if s['length']:
        lines += ['Gallery length against MyAnimeList, taken-in movies: ' +
                  ', '.join(f'{k} {n}' for k, n in s['length'].items()) +
                  '. `short` and `long` galleries are partial or padded on Fancaps; they are kept.', '']
    lines += ['## Reasons', '', '| Verdict and reason | Movies |', '| --- | ---: |']
    lines += [f'| `{k}` | {n} |' for k, n in s['reasons'].items()]
    return '\n'.join(lines) + '\n'


def build_tree(ledger: Dict[str, dict], table: pa.Table, tree: str, listing_stamp: str) -> Dict[str, str]:
    """Write the four files under ``tree``; ``{repository path: local path}``."""
    os.makedirs(tree, exist_ok=True)
    counts = row_counts(table)
    for key, entry in ledger.items():
        entry['rows'] = counts.get(int(key), 0)
    write_table(table, os.path.join(tree, 'movies.parquet'))
    with open(os.path.join(tree, 'movies.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(included(ledger), f, ensure_ascii=False, indent=1)
    with open(os.path.join(tree, 'README.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(render_readme(ledger))
    files = {name: os.path.join(tree, name) for name in FILES if name != 'meta.json'}
    rows_by_file = {'movies.parquet': table.num_rows}
    meta = dict(
        format_version=FORMAT_VERSION, pipeline_version=PIPELINE_VERSION,
        exist_movie_ids=sorted(int(k) for k, n in counts.items() if n),
        listing=dict(count=len(ledger), checked_at=listing_stamp), counts=summarize(ledger),
        files={name: dict(sha256=sha256_of(path), size=os.path.getsize(path), rows=rows_by_file.get(name))
               for name, path in sorted(files.items())},
        movies={k: ledger[k] for k in sorted(ledger, key=int)})
    with open(os.path.join(tree, 'meta.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(meta, f, ensure_ascii=False, sort_keys=True, indent=None, separators=(',', ':'))
    files['meta.json'] = os.path.join(tree, 'meta.json')
    return files


def audit_tree(tree: str) -> List[str]:
    """Problems found by reading the staged files back; empty when the tree is consistent."""
    problems: List[str] = []
    with open(os.path.join(tree, 'meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    ledger: Dict[str, dict] = meta['movies']
    for name, info in meta['files'].items():
        path = os.path.join(tree, name)
        if not os.path.exists(path):
            problems.append(f'{name} is listed in meta.json but missing')
        elif sha256_of(path) != info['sha256'] or os.path.getsize(path) != info['size']:
            problems.append(f'{name} does not match the hash in meta.json')
    for key, e in ledger.items():
        if e['verdict'] not in VERDICTS:
            problems.append(f'movie {key} has the verdict {e["verdict"]!r}')
        if (e['verdict'] == 'include') != bool(e['mal_ids']):
            problems.append(f'movie {key}: verdict {e["verdict"]} with mal_ids {e["mal_ids"]}')
        if e['verdict'] != 'include' and e.get('rows') and not e.get('gone'):
            problems.append(f'movie {key} is not taken in but has {e["rows"]} rows')
    path = os.path.join(tree, 'movies.parquet')
    try:
        check_table(path, {int(k): e.get('rows') or 0 for k, e in ledger.items()})
    except ValueError as err:
        problems.append(str(err))
        return problems
    table = read_table(path)
    names = {}
    for movie_id, name, url in zip(table['movie_id'].to_pylist(), table['movie_name'].to_pylist(),
                                   table['movie_url'].to_pylist()):
        names[movie_id] = (name, url)
    for movie_id, (name, url) in names.items():
        e = ledger.get(str(movie_id))
        if e is None or (e['title'], e['url']) != (name, url):
            problems.append(f'rows of movie {movie_id} carry a name or url the ledger does not')
    if meta['exist_movie_ids'] != sorted(names):
        problems.append('exist_movie_ids is not the set of movies in the table')
    with open(os.path.join(tree, 'movies.json'), encoding='utf-8') as f:
        if json.load(f) != included(ledger):
            problems.append('movies.json is not what the ledger says')
    with open(os.path.join(tree, 'README.md'), encoding='utf-8') as f:
        if f.read() != render_readme(ledger):
            problems.append('README.md is not what the ledger says')
    if meta['counts'] != summarize(ledger):
        problems.append('counts in meta.json are not what the ledger says')
    return problems
