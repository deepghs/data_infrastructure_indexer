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
from .readme import compute_stats, render_figures, render_readme
from .table import check_table, read_table, row_counts, write_table

FORMAT_VERSION = 2
FILES = ('movies.parquet', 'movies.json', 'README.md', 'meta.json')
FIGURE_NAMES = tuple(f'figures/{name}' for name in (
    'images_per_movie.png', 'movies_per_year.png', 'top_movies.png', 'growth.png'))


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


def build_tree(ledger: Dict[str, dict], table: pa.Table, tree: str, listing_stamp: str) -> Dict[str, str]:
    """Write the four files under ``tree``; ``{repository path: local path}``."""
    os.makedirs(tree, exist_ok=True)
    if table.num_rows:  # the card is rendered from the table as it will be read back
        table = table.sort_by([('id', 'descending')])
    counts = row_counts(table)
    for key, entry in ledger.items():
        entry['rows'] = counts.get(int(key), 0)
    write_table(table, os.path.join(tree, 'movies.parquet'))
    with open(os.path.join(tree, 'movies.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(included(ledger), f, ensure_ascii=False, indent=1)
    with open(os.path.join(tree, 'README.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write(render_readme(ledger, table))
    files = {name: os.path.join(tree, name) for name in FILES if name != 'meta.json'}
    if table.num_rows:
        render_figures(compute_stats(ledger, table), os.path.join(tree, 'figures'))
        files.update({name: os.path.join(tree, *name.split('/')) for name in FIGURE_NAMES})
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
        if f.read() != render_readme(ledger, table):
            problems.append('README.md is not what the ledger says')
    if meta['counts'] != summarize(ledger):
        problems.append('counts in meta.json are not what the ledger says')
    return problems
