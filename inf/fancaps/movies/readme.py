"""The dataset card of ``fancaps_anime_movies_index``: scale, status, columns and a few distribution plots.

Modelled on the card of the anime index (:mod:`inf.fancaps.readme`). The text is a pure function of the ledger
and the table, so :mod:`.stage` can render it again from the staged files and prove the card belongs to the
data it describes; the plots are drawn from the same numbers and their hashes travel in ``meta.json``.
"""
import math
import os
from collections import Counter
from typing import Dict, List

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
from hfutils.utils import number_to_tag  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from inf.fancaps.mal.render import esc, link  # noqa: E402
from inf.fancaps.readme import INK_2, SERIES, SURFACE, _figure, _hist, _short, _style  # noqa: E402
from .judge import movie_year  # noqa: E402
from .ledger import length_class, summarize  # noqa: E402
from .site import CDN_URL  # noqa: E402
from .table import row_counts  # noqa: E402

FIGURES = [
    ('images_per_movie.png', 'Images per movie'),
    ('movies_per_year.png', 'Movies taken in, by the year in their title'),
    ('top_movies.png', 'The 20 largest movies by images'),
    ('growth.png', 'Cumulative images along the image id'),
]
SAMPLE_COUNT = 12
LATEST_COUNT = 15


def compute_stats(ledger: Dict[str, dict], table: pa.Table) -> dict:
    """Numbers the card and the plots need; every one of them is a function of the ledger and the table."""
    counts = row_counts(table)
    ids = sorted(counts)
    ids_array = table['id'].to_numpy() if table.num_rows else np.zeros(0, dtype=np.int64)
    years = Counter(movie_year(ledger[str(i)]['title']) for i in ids)
    mal_ids = {m for e in ledger.values() if e['verdict'] == 'include' for m in e['mal_ids']}
    return dict(
        images=int(table.num_rows), movies=len(ids), mal_entries=len(mal_ids),
        min_id=int(ids_array.min()) if len(ids_array) else 0, max_id=int(ids_array.max()) if len(ids_array) else 0,
        movie_ids=ids, per_movie=np.array([counts[i] for i in ids], dtype=np.int64),
        names={i: ledger[str(i)]['title'] for i in ids}, years=years,
        sorted_ids=np.sort(ids_array))


def _quantiles(values: np.ndarray) -> Dict[str, int]:
    return {k: int(np.percentile(values, q)) for k, q in (('p10', 10), ('median', 50), ('p90', 90), ('p99', 99))}


def _by_year(path: str, title: str, stats: dict):
    fig, ax = _figure(title)
    dated = {y: n for y, n in stats['years'].items() if y}
    if dated:
        lo, hi = min(dated), max(dated)
        xs = list(range(lo, hi + 1))
        ax.bar(xs, [dated.get(y, 0) for y in xs], color=SERIES, width=0.8, edgecolor=SURFACE, linewidth=0.6)
    ax.set_xlabel('year in the title')
    ax.set_ylabel('movies')
    ax.grid(axis='x', visible=False)
    undated = stats['years'].get(None, 0)
    if undated:
        ax.annotate(f'{undated:,} movies have no year in their title', xy=(0.02, 0.9), xycoords='axes fraction',
                    color=INK_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _top(path: str, title: str, stats: dict):
    fig, ax = _figure(title)
    order = np.argsort(-stats['per_movie'], kind='stable')[:20][::-1]
    labels = [stats['names'][stats['movie_ids'][i]] for i in order]
    labels = [(t[:38] + '…') if len(t) > 38 else t for t in labels]
    values = [int(stats['per_movie'][i]) for i in order]
    ax.barh(range(len(values)), values, color=SERIES, height=0.62, edgecolor=SURFACE, linewidth=1.2)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.grid(axis='y', visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(_short))
    ax.set_xlabel('images')
    ax.annotate(f'{values[-1]:,}', xy=(values[-1], len(values) - 1), xytext=(5, 0), textcoords='offset points',
                va='center', color=INK_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _growth(path: str, title: str, stats: dict):
    fig, ax = _figure(title)
    x = stats['sorted_ids']
    step = max(1, len(x) // 2000)
    ax.plot(x[::step], np.arange(1, len(x) + 1)[::step], color=SERIES, linewidth=2.0)
    ax.set_xlabel('image id')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.set_ylabel('images')
    ax.yaxis.set_major_formatter(FuncFormatter(_short))
    ax.annotate(f'{len(x):,} images in {stats["movies"]:,} movies', xy=(x[-1], len(x)), xytext=(-8, -16),
                textcoords='offset points', ha='right', color=INK_2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_figures(stats: dict, directory: str) -> List[str]:
    """Write the plots into ``directory``; returns the file names. Needs at least one movie in the table."""
    _style()
    os.makedirs(directory, exist_ok=True)
    per_movie = stats['per_movie']
    upper = max(500, int(math.ceil(np.percentile(per_movie, 99) / 500.0) * 500))
    _hist(os.path.join(directory, FIGURES[0][0]), FIGURES[0][1], per_movie, 'images in the movie', 'images',
          upper=upper, width=max(25, upper // 40))
    _by_year(os.path.join(directory, FIGURES[1][0]), FIGURES[1][1], stats)
    _top(os.path.join(directory, FIGURES[2][0]), FIGURES[2][1], stats)
    _growth(os.path.join(directory, FIGURES[3][0]), FIGURES[3][1], stats)
    return [name for name, _ in FIGURES]


def samples_of(table: pa.Table) -> List[dict]:
    """One row from each of the movies holding the newest images (the table starts with the newest)."""
    seen, out = set(), []
    for row in table.slice(0, min(table.num_rows, 50000)).to_pylist():
        if row['movie_id'] not in seen:
            seen.add(row['movie_id'])
            out.append(row)
            if len(out) >= SAMPLE_COUNT:
                break
    return out


def render_readme(ledger: Dict[str, dict], table: pa.Table) -> str:
    """The dataset card text."""
    s = summarize(ledger)
    v = s['verdicts']
    stats = compute_stats(ledger, table)
    lines = [
        '---', 'license: other', 'task_categories:', '- image-classification',
        '- zero-shot-image-classification', '- text-to-image', 'language:', '- en', '- ja', '- zh', 'tags:', '- art',
        '- anime', '- movie', '- not-for-all-audiences', 'size_categories:', f'- {number_to_tag(stats["images"])}',
        'annotations_creators:', '- no-annotation', 'source_datasets:', '- fancaps', '---', '',
        '# Fancaps anime movies: index', '',
        'One row per screenshot of the movies section of [Fancaps](https://fancaps.net/movies/) that has an entry '
        'on [MyAnimeList](https://myanimelist.net/): the screenshot id, where its bytes live, and which movie it '
        'belongs to. No image bytes are stored here.', '',
        'The section is mostly live action, so no movie is read blindly. Every movie of the site is first matched '
        'to MyAnimeList, and only the ones MyAnimeList lists are taken in: any country, any style of animation, '
        'and any MyAnimeList type (Movie, OVA, ONA, Special, TV Special). The verdict on **every** movie, taken in '
        'or skipped, with its reason and MyAnimeList ids, is kept in `meta.json`. The anime section is indexed '
        'separately in `deepghs/fancaps_index`.', '',
        'The cases the judges cannot settle are reviewed by hand: frames of the gallery are looked at to tell which '
        'film it is, the MyAnimeList site is searched, and the running time is compared. Those verdicts carry the '
        'method `reviewed`; a reviewed live action film (reason `not_anime`) is discarded for good.', '',
    ]
    if stats['movies']:
        per_movie = _quantiles(stats['per_movie'])
        lines += [
            '## Scale', '',
            '| | |', '|:--|--:|',
            f'| screenshots | {stats["images"]:,} |',
            f'| movies taken in | {stats["movies"]:,} |',
            f'| MyAnimeList entries matched | {stats["mal_entries"]:,} |',
            f'| screenshot id range | {stats["min_id"]:,} to {stats["max_id"]:,} |',
            f'| screenshots per movie, median (p10 to p90) | {per_movie["median"]:,} '
            f'({per_movie["p10"]:,} to {per_movie["p90"]:,}) |',
            '', f'One movie in a hundred holds more than {per_movie["p99"]:,} screenshots, and the largest alone '
            f'is {int(stats["per_movie"].max()):,} of them.', '',
            f'![images per movie](figures/{FIGURES[0][0]})', '',
            f'![movies per year](figures/{FIGURES[1][0]})', '',
            f'![largest movies](figures/{FIGURES[2][0]})', '',
            f'![growth](figures/{FIGURES[3][0]})', '',
        ]
    lines += [
        '## Status', '',
        '| | movies |', '|:--|--:|',
        f'| decided so far | {s["movies"]:,} |',
        f'| taken in (`include`) | {v["include"]:,} |',
        f'| skipped, no MyAnimeList entry (`skip`) | {v["skip"]:,} |',
        f'| not settled yet (`pending`) | {v["pending"]:,} |', '',
        'A skipped movie is not skipped for good: MyAnimeList is often late, so recent movies are decided again '
        'every week and older ones every few months. A taken-in movie whose gallery changed is read again.', '',
    ]
    if s['length']:
        lines += ['Gallery length against the MyAnimeList running time (about two screenshots a second), '
                  'taken-in movies: ' + ', '.join(f'{k} {n:,}' for k, n in s['length'].items()) +
                  '. `short` and `long` galleries are partial or padded on Fancaps and are kept.', '']
    lines += ['| verdict and reason | movies |', '|:--|--:|']
    lines += [f'| `{k}` | {n:,} |' for k, n in s['reasons'].items()]
    lines += ['']
    taken = [(int(k), e) for k, e in ledger.items() if e['verdict'] == 'include' and e.get('rows')]
    if taken:
        lines += ['## Latest taken-in movies', '',
                  'The movies with the highest Fancaps ids.', '',
                  '| id | movie | MyAnimeList | images | length |', '|--:|:--|:--|--:|:--|']
        for movie_id, e in sorted(taken, reverse=True)[:LATEST_COUNT]:
            mal = ', '.join(f'[{m}](https://myanimelist.net/anime/{m})' for m in e['mal_ids'])
            lines.append(f'| {movie_id} | {link(e["title"], e["url"])} | {mal} | {e["rows"]:,} | '
                         f'{length_class(e.get("ratio")) or "-"} |')
        lines += ['']
    lines += [
        '## Files', '',
        '| file | content |', '|:--|:--|',
        '| `movies.parquet` | the screenshots, one row each, sorted by `id` largest first |',
        '| `movies.json` | the taken-in movies with their MyAnimeList ids, screenshot counts and length class |',
        '| `meta.json` | the ledger of every movie of the site, and the hashes and row counts of the files; '
        'it is what makes a run incremental |', '',
        '## Columns', '',
        '| column | type | meaning |', '|:--|:--|:--|',
        '| `id` | int64 | screenshot id, unique; the table is sorted by it, largest first |',
        f'| `url` | string | full-size image, always `{CDN_URL}` |',
        '| `thumbnail_url` | string | thumbnail address exactly as the site page gave it |',
        '| `movie_id` | int64 | movie id on the site |',
        '| `movie_name` | string | movie title as the site lists it |',
        '| `movie_url` | string | the movie\'s gallery page |', '',
        'Screenshot ids share their number space with the anime index (`deepghs/fancaps_index`) but name different '
        'files, so the two tables must not be merged; `url` always points at the right place. A movie has no '
        'episode level.', '',
    ]
    if stats['movies']:
        lines += ['## Sample records', '',
                  'One screenshot from each of the movies that hold the newest screenshots.', '',
                  '| id | movie_name | movie_id | url |', '|--:|:--|--:|:--|']
        for r in samples_of(table):
            lines.append(f'| {r["id"]} | {esc(r["movie_name"])} | {r["movie_id"]} | {esc(r["url"])} |')
        lines += ['']
    return '\n'.join(lines)
