"""Human-readable pages of the movies MAL match: the dataset card, a paged list of the movies with a
MyAnimeList entry, an attention list, a yearbook, a studio index and one page per movie.

Every function is a pure function of the tables and of ``meta`` (timestamp, source revision, repository and
hub), so a commit can be audited by rendering again from the parquet files it contains and comparing bytes.
Every link is absolute: the hub resolves no relative link and no image relative to the file.
"""
from collections import Counter
from typing import Dict, List, Optional

from hfutils.repository.url import hf_hub_repo_file_url
from huggingface_hub import hf_hub_url

from inf.fancaps.mal.render import (REVISION, anime_facts, anime_title, cover_img, entry_year, esc, link,
                                    studio_path, year_path)
from inf.fancaps.mal.safety import safe_link_target
from inf.fancaps.movies.judge import movie_year
from .tables import EVIDENCE, STATUS_ORDER, Tables, summarize

#: Bumped when the pages change shape, so a run rewrites every page of an older render.
RENDER_VERSION = 3
LATEST_MOVIES = 30
TOP_STUDIOS = 30
MOVIES_PER_PAGE = 100
ATTENTION_MAX = 500
_COVER_WIDTH = 56
_DETAIL_COVER_WIDTH = 96

STATUS_LABEL = {'exact': '✅ exact', 'unresolved': '❓ unresolved', 'not_on_mal': '🚫 not on MAL'}
STATUS_MEANING = {
    'exact': 'the movie maps to the listed MyAnimeList entries; the index took it in with its rule or two '
             'independent judges and the checks against the full entries passed, or it was reviewed by hand',
    'unresolved': 'the index could not settle it, or a check failed; the candidate entries are listed as hints',
    'not_on_mal': 'the index found no MyAnimeList entry (usually MAL is just late; the movie is decided again)',
}
EVIDENCE_MEANING = {
    'title': 'an entry carries the title nearly verbatim and its year fits the year in the title',
    'duration': 'the screenshot count matches the MyAnimeList running time',
    'consensus': 'two judges agree and the checks pass, nothing objective beyond that',
    'reviewed': 'reviewed by hand: frames of the gallery, the MyAnimeList site and the running times were compared',
}


def movie_path(movie_id: int) -> str:
    return f'movies/{movie_id // 1000:03d}/{movie_id}.md'


def page_path(number: int) -> str:
    return f'movies/pages/{number:04d}.md'


def listed(tables: Tables) -> List[dict]:
    """The movies that have a MyAnimeList entry or candidates, newest first."""
    return [m for m in tables.movies if m['status'] != 'not_on_mal']


def filed_year(m: dict, anime: Dict[int, dict]) -> Optional[int]:
    """The year a movie is filed under: the earliest year its matched entries first aired, else that of its
    candidates, else the year in its Fancaps title, else None."""
    for ids in (m['mal_ids'], m['candidate_mal_ids']):
        years = [y for y in (entry_year(anime[i]) for i in ids) if y]
        if years:
            return min(years)
    return movie_year(m['fancaps_title'])


def first_aired(m: dict, anime: Dict[int, dict]) -> str:
    dates = [d for d in (anime[i].get('aired_from') for i in (m['mal_ids'] or m['candidate_mal_ids'])) if d]
    return min(dates) if dates else '9999'


def _pct(part: int, whole: int) -> str:
    return f'{100 * part / whole:.1f}%' if whole else '–'


def _size_tag(n: int) -> str:
    for limit, tag in ((1000, 'n<1K'), (10000, '1K<n<10K'), (100000, '10K<n<100K')):
        if n < limit:
            return tag
    return '100K<n<1M'


class Index:
    """Lookups over the tables, built once per render."""

    def __init__(self, tables: Tables, meta: dict):
        self.meta = meta
        self.anime = {r['mal_id']: r for r in tables.mal_anime}
        self.mal_ep: Dict[int, List[dict]] = {}
        for r in tables.mal_episodes:
            self.mal_ep.setdefault(r['mal_anime_id'], []).append(r)
        self.listed = listed(tables)
        self.by_year: Dict[Optional[int], List[dict]] = {}
        for m in self.listed:
            self.by_year.setdefault(filed_year(m, self.anime), []).append(m)
        for movies in self.by_year.values():
            movies.sort(key=lambda m: (first_aired(m, self.anime), m['fancaps_movie_id']))
        self.studios: Dict[int, dict] = {}
        for m in self.listed:
            credited = {}
            for mal_id in m['mal_ids']:
                for s in self.anime[mal_id].get('studios') or []:
                    credited.setdefault(s['mal_id'], s)
            for studio_id, s in credited.items():
                self.studios.setdefault(studio_id, dict(id=studio_id, name=s['name'], url=s['url'], movies=[]))
                self.studios[studio_id]['movies'].append(m)
        for studio in self.studios.values():
            studio['movies'].sort(key=lambda m: (first_aired(m, self.anime), m['fancaps_movie_id']), reverse=True)
        self.studio_order: List[int] = sorted(
            self.studios, key=lambda i: (-len(self.studios[i]['movies']), self.studios[i]['name'].casefold(), i))
        self.years: List[Optional[int]] = sorted((y for y in self.by_year if y), reverse=True) + (
            [None] if None in self.by_year else [])

    def page(self, path: str) -> str:
        return hf_hub_repo_file_url(self.meta['repository'], path, 'dataset', REVISION, endpoint=self.meta['endpoint'])

    def raw(self, path: str) -> str:
        return hf_hub_url(self.meta['repository'], path, repo_type='dataset', revision=REVISION,
                          endpoint=self.meta['endpoint'])


# --- one row per movie -------------------------------------------------------------------------------
def _mal_cell(m: dict, index: Index, limit: int = 3) -> str:
    ids, prefix = m['mal_ids'], ''
    if not ids:
        ids, prefix = m['candidate_mal_ids'], '<i>candidates</i><br>'
    if not ids:
        return '—'
    lines = []
    for mal_id in ids[:limit]:
        row = index.anime[mal_id]
        lines.append(f'{link(anime_title(row), row["mal_url"])} <sub>{esc(anime_facts(row))}</sub>')
    if len(ids) > limit:
        lines.append(f'<i>+{len(ids) - limit} more</i>')
    return prefix + '<br>'.join(lines)


def _cover(m: dict, index: Index, width: int = _COVER_WIDTH) -> str:
    for mal_id in m['mal_ids'] or m['candidate_mal_ids']:
        html = cover_img(index.anime[mal_id], index, width)
        if html:
            return html
    return ''


def _length_cell(m: dict) -> str:
    if m['length'] is None:
        return ''
    return f'{m["length"]} <sub>{m["duration_ratio"]:.2f}×</sub>'


MOVIE_TABLE_HEAD = ['| | Fancaps | MyAnimeList | 📷 | Length | Status | |', '|:--:|:--|:--|--:|:--|:--|:--|']


def movie_line(m: dict, index: Index) -> str:
    cells = [_cover(m, index),
             f'{link(m["fancaps_title"], m["fancaps_url"])}<br><sub>Fancaps {m["fancaps_movie_id"]}</sub>',
             _mal_cell(m, index), f'{m["fancaps_image_count"]:,}', _length_cell(m), STATUS_LABEL[m['status']],
             link('details', index.page(movie_path(m['fancaps_movie_id'])))]
    return '| ' + ' | '.join(cells) + ' |'


def _counts_cells(movies: List[dict]) -> str:
    exact = sum(1 for m in movies if m['status'] == 'exact')
    return (f'{len(movies):,} | {exact:,} | {len(movies) - exact:,} | '
            f'{sum(m["fancaps_image_count"] for m in movies):,}')


def _active_years(movies: List[dict], anime: Dict[int, dict]) -> str:
    years = [y for y in (filed_year(m, anime) for m in movies) if y]
    if not years:
        return ''
    return str(min(years)) if min(years) == max(years) else f'{min(years)}–{max(years)}'


def _studio_table(index: Index, studio_ids: List[int]) -> List[str]:
    lines = ['| Studio | Movies | ✅ Exact | Not exact | 📷 Screenshots | Active | |',
             '|:--|--:|--:|--:|--:|:--|:--|']
    for studio_id in studio_ids:
        studio = index.studios[studio_id]
        lines.append(f'| {link(studio["name"], studio["url"])} | {_counts_cells(studio["movies"])} | '
                     f'{_active_years(studio["movies"], index.anime)} | '
                     f'{link("details", index.page(studio_path(studio_id)))} |')
    return lines


# --- pages -------------------------------------------------------------------------------------------
def render_root(tables: Tables, index: Index, meta: dict) -> str:
    s = summarize(tables)
    n_listed = len(index.listed)
    lines = [
        '---', 'license: other', 'language:', '- en', '- ja', '- zh', 'tags:', '- anime', '- movie', '- myanimelist',
        '- fancaps', '- entity-matching', 'size_categories:', f'- {_size_tag(s["movies"])}', 'source_datasets:',
        f'- {meta["source_repo"]}', '---', '',
        '# Fancaps movies ⇄ MyAnimeList id mapping', '',
        'Every movie of the [Fancaps](https://fancaps.net/movies/) movies section, matched to its '
        '[MyAnimeList](https://myanimelist.net/) entry or entries. The section is mostly live action; the movies '
        'that MyAnimeList lists (any country, any style of animation, and any MyAnimeList type) are the ones that '
        'have a Fancaps screenshot index. A movie has no episodes, so the mapping is one row per movie, and '
        'nothing in it is a guess: what could not be proven stays marked as such and is looked at again every '
        'week.', '',
        '## At a glance', '',
        '| | movies |', '|:--|--:|']
    for status in STATUS_ORDER:
        n = s['movies_by_status'][status]
        lines.append(f'| {STATUS_LABEL[status]} | {n:,} ({_pct(n, s["movies"])}) |')
    lines += [
        f'| **total** | **{s["movies"]:,}** |', '',
        f'{s["mal_anime"]:,} MyAnimeList entries are referenced, with {s["covers"]:,} covers stored in this '
        f'repository; {s["images"]:,} Fancaps screenshots belong to the movies that have an entry. The source is the '
        f'dataset `{meta["source_repo"]}` at revision `{meta["source_revision"][:8]}`, which lists '
        f'{meta["source_movies"]:,} movies; this snapshot covers {s["movies"]:,} of them '
        f'({_pct(s["movies"], meta["source_movies"])})'
        + (f', {meta["discarded"]:,} more were reviewed as live action and are left out' if meta.get('discarded')
           else '') + f'. Generated {meta["generated_at"]}.', '',
        '## Latest movies', '',
        f'The {min(LATEST_MOVIES, n_listed)} newest movies with a MyAnimeList entry, by Fancaps id. All of them '
        f'are under [all movies]({index.page("movies/README.md")}); the ones still waiting for a proof are under '
        f'[needs attention]({index.page("attention/README.md")}).', ''] + MOVIE_TABLE_HEAD
    lines += [movie_line(m, index) for m in index.listed[:LATEST_MOVIES]]
    lines += ['', '## Yearbook', '',
              'Every movie filed under the year its earliest matched MyAnimeList entry first aired (a movie with '
              'no match yet is filed under its candidates, or under the year in its Fancaps title). A year opens a '
              'page with all of its movies, in air order, in the same form as the table above.', '',
              '| Year | Movies | ✅ Exact | Not exact | 📷 Screenshots | |', '|:--|--:|--:|--:|--:|:--|']
    for year in index.years:
        lines.append(f'| **{year or "Unknown"}** | {_counts_cells(index.by_year[year])} | '
                     f'{link("details", index.page(year_path(year)))} |')
    lines += ['', '## Studios', '',
              f'The {min(TOP_STUDIOS, len(index.studio_order))} studios with the most movies, of '
              f'{len(index.studio_order):,}. A movie is listed under every studio credited on any of its matched '
              f'entries. All of them are on [the studio index]({index.page("studios/README.md")}).', '']
    lines += _studio_table(index, index.studio_order[:TOP_STUDIOS])
    lines += ['', '## Browse', '',
              f'- [All movies]({index.page("movies/README.md")}) with a MyAnimeList entry, newest first, '
              f'{MOVIES_PER_PAGE} to a page',
              f'- [Studios]({index.page("studios/README.md")}): every studio with its movies',
              f'- [Needs attention]({index.page("attention/README.md")}): movies not settled yet, and exact movies '
              f'whose gallery length does not fit', '',
              '## Tables', '', '| file | one row per | key columns |', '|:--|:--|:--|',
              '| `movies.parquet` | Fancaps movie of the index | `fancaps_movie_id`, `status`, `mal_ids`, '
              '`candidate_mal_ids`, `evidence`, `length` |',
              '| `mal_anime.parquet` | referenced MAL entry | `mal_id`, `title`, `type`, `cover_path`, `raw_json` |',
              '| `mal_episodes.parquet` | episode of those entries that are not films | `mal_anime_id`, '
              '`mal_episode_id`, `title` |', '',
              'A movie maps to `mal_ids`: one entry normally, several where MyAnimeList splits a work into parts '
              '(a collection of short films), none where MyAnimeList has no entry. Every MyAnimeList entry keeps '
              'the complete payload it was read as (`raw_json`) and the time it was read (`fetched_at`).', '',
              '```python', 'import pandas as pd', 'from huggingface_hub import hf_hub_download', '',
              f'path = hf_hub_download("{meta["repository"]}", "movies.parquet", repo_type="dataset")',
              'movies = pd.read_parquet(path)',
              'exact = movies[movies["status"] == "exact"]', '```', '',
              '## Statuses', '', '| status | meaning |', '|:--|:--|']
    lines += [f'| {STATUS_LABEL[status]} | {STATUS_MEANING[status]} |' for status in STATUS_ORDER]
    lines += ['',
              '`not_on_mal` and `unresolved` are observations at the time of the check, not facts: a new film often '
              'is not on MyAnimeList yet. They are decided again by the index every week.', '',
              '## How an answer becomes exact', '',
              'The index (`' + meta['source_repo'] + '`) first matches each movie to MyAnimeList: a MyAnimeList '
              'title search, a deterministic rule for a title that an entry carries nearly verbatim with a fitting '
              'year, and for the rest two independently prompted language models that search and answer, which '
              'must agree. This repository then reads the full entries and checks the answer with code: the '
              'title must be close to a title of an entry, the year in the title must fit the year the entry aired. '
              'A movie is `exact` only where the index took it in and the checks pass. What the judges cannot '
              'settle is reviewed by hand (frames of the gallery, the MyAnimeList site, the running times), so '
              'nothing is left open: a reviewed film either maps to its entries or is not on MyAnimeList, and a '
              'reviewed live action film is left out.', '',
              '`evidence` says what backs an exact movie beyond that agreement:', '',
              '| evidence | exact movies | meaning |', '|:--|--:|:--|']
    lines += [f'| `{name}` | {s["evidence"].get(name, 0):,} | {EVIDENCE_MEANING[name]} |' for name in EVIDENCE]
    lines += ['', '`length` compares the screenshot count with the MyAnimeList running time (Fancaps takes a frame '
              'about every two seconds): `ok` within 30 percent, `short` and `long` mean the gallery on Fancaps is '
              'partial or padded. It never changes which entry the movie maps to.']
    return '\n'.join(lines) + '\n'


def _studio_links(entry: dict, index: Index) -> str:
    return ', '.join(link(s['name'], index.page(studio_path(s['mal_id']))) for s in entry.get('studios') or []
                     if s['mal_id'] in index.studios)


def render_movie(m: dict, index: Index) -> str:
    lines = [f'# {esc(m["fancaps_title"])}', '',
             f'[⬅ all movies]({index.page("movies/README.md")}) · [dataset card]({index.page("README.md")}) · '
             f'{link("Fancaps", m["fancaps_url"])}', '',
             f'**{STATUS_LABEL[m["status"]]}** · {m["fancaps_image_count"]:,} screenshots on Fancaps · '
             + (f'evidence `{m["evidence"]}` · ' if m['evidence'] else '')
             + (f'length {m["length"]} ({m["duration_ratio"]:.2f}× the MyAnimeList running time) · '
                if m['length'] else '')
             + f'decided by the index {m["index_checked_at"]} · method `{m["method"]}`, reason '
               f'`{m["index_reason"]}`']
    if m.get('note'):
        lines += ['', f'> {esc(m["note"])}']
    lines += ['', '## MyAnimeList entries', '']
    entries = [(i, 'matched') for i in m['mal_ids']] + [(i, 'candidate') for i in m['candidate_mal_ids']]
    if entries:
        lines += ['| | entry | facts | studios | aired | MAL status | role |', '|:--:|:--|:--|:--|:--|:--|:--|']
        for mal_id, role in entries:
            row = index.anime[mal_id]
            aired = ' → '.join(x for x in (row.get('aired_from'), row.get('aired_to')) if x)
            minutes = f'{row["duration_sec"] // 60} min' if row.get('duration_sec') else ''
            lines.append(f'| {cover_img(row, index, _DETAIL_COVER_WIDTH)} | '
                         f'{link(anime_title(row), row["mal_url"])}<br><sub>MAL {mal_id}</sub> | '
                         f'{esc(anime_facts(row))} {esc(minutes)} | {_studio_links(row, index)} | {esc(aired)} | '
                         f'{esc(row.get("status"))} | {role} |')
        parts = [(i, index.mal_ep.get(i)) for i, _ in entries if index.mal_ep.get(i)]
        for mal_id, eps in parts:
            entry = index.anime[mal_id]
            lines += ['', f'### Episodes of {link(anime_title(entry), entry["mal_url"])} <sub>MAL {mal_id}</sub>', '',
                      '| # | title | aired |', '|--:|:--|:--|']
            lines += [f'| {e["mal_episode_id"]} | {link(e["title"] or "", e["url"])} | {esc(e["aired"])} |'
                      for e in eps]
    else:
        lines.append('MyAnimeList has no entry for this movie (yet).')
    return '\n'.join(lines) + '\n'


def render_pages(tables: Tables, index: Index) -> Dict[str, str]:
    """``movies/README.md`` and the numbered pages under ``movies/pages``."""
    movies = index.listed
    pages = [movies[i:i + MOVIES_PER_PAGE] for i in range(0, len(movies), MOVIES_PER_PAGE)]
    root = 'movies/README.md'
    counts = Counter(m['status'] for m in movies)
    lines = ['# All movies', '',
             f'[⬅ dataset card]({index.page("README.md")}) · [needs attention]({index.page("attention/README.md")})',
             '', f'{len(movies):,} movies with a MyAnimeList entry or candidates, newest first, {MOVIES_PER_PAGE} to '
             'a page. ' + ', '.join(f'{STATUS_LABEL[s]} {counts.get(s, 0):,}' for s in STATUS_ORDER[:2]) + '. '
             f'{len(tables.movies) - len(movies):,} more movies have no entry on MyAnimeList; they are in '
             '`movies.parquet`.', '', '| page | Fancaps ids | movies |', '|--:|:--|--:|']
    for number, page in enumerate(pages, 1):
        lines.append(f'| {link(str(number), index.page(page_path(number)))} | '
                     f'{page[0]["fancaps_movie_id"]} down to {page[-1]["fancaps_movie_id"]} | {len(page)} |')
    files = {root: '\n'.join(lines) + '\n'}
    for number, page in enumerate(pages, 1):
        nav = [f'[⬅ all movies]({index.page(root)})']
        if number > 1:
            nav.append(f'[‹ page {number - 1}]({index.page(page_path(number - 1))})')
        if number < len(pages):
            nav.append(f'[page {number + 1} ›]({index.page(page_path(number + 1))})')
        body = [f'# Movies, page {number} of {len(pages)}', '', ' · '.join(nav), ''] + MOVIE_TABLE_HEAD
        files[page_path(number)] = '\n'.join(body + [movie_line(m, index) for m in page]) + '\n'
    return files


def render_attention(tables: Tables, index: Index) -> str:
    open_ = [m for m in index.listed if m['status'] != 'exact']
    odd = [m for m in index.listed if m['status'] == 'exact' and m['length'] in ('short', 'long')]
    todo = open_ + odd
    lines = ['# Needs attention', '',
             f'[⬅ dataset card]({index.page("README.md")}) · [all movies]({index.page("movies/README.md")})', '',
             (f'{len(open_):,} movies are not settled; they are decided again on every run.' if open_
              else 'No movie is left unresolved.')
             + (f' {len(odd):,} exact movies have a gallery on Fancaps that is short or long against the MyAnimeList '
                f'running time (a partial or padded upload); which entry they map to is not in doubt.' if odd else '')
             + (f' The newest {ATTENTION_MAX} are listed.' if len(todo) > ATTENTION_MAX else ''), '']
    if not todo:
        return '\n'.join(lines + ['Nothing is waiting.']) + '\n'
    lines += ['| | Fancaps | MyAnimeList | Status | why | |', '|:--:|:--|:--|:--|:--|:--|']
    for m in todo[:ATTENTION_MAX]:
        why = m.get('note') if m['status'] != 'exact' else f'gallery length {m["length"]} ({m["duration_ratio"]:.2f}×)'
        lines.append('| ' + ' | '.join([
            _cover(m, index),
            f'{link(m["fancaps_title"], m["fancaps_url"])}<br><sub>Fancaps {m["fancaps_movie_id"]}</sub>',
            _mal_cell(m, index), STATUS_LABEL[m['status']], esc(why or '')[:160],
            link('details', index.page(movie_path(m['fancaps_movie_id'])))]) + ' |')
    return '\n'.join(lines) + '\n'


def render_studios(index: Index) -> Dict[str, str]:
    root = 'studios/README.md'
    files = {root: '\n'.join(
        ['# Studios', '', f'[⬅ dataset card]({index.page("README.md")})', '',
         f'{len(index.studio_order):,} studios, the one with the most movies first. A movie is listed under every '
         f'studio credited on any of its matched entries; movies that are not matched have no studio.', '']
        + _studio_table(index, index.studio_order)) + '\n'}
    for studio_id in index.studio_order:
        studio = index.studios[studio_id]
        movies = studio['movies']
        lines = [f'# {esc(studio["name"])}', '',
                 f'[⬅ dataset card]({index.page("README.md")}) · [all studios]({index.page(root)}) · '
                 f'[on MyAnimeList]({safe_link_target(studio["url"]) or index.page(root)})', '',
                 f'{len(movies):,} movies, {sum(m["fancaps_image_count"] for m in movies):,} screenshots, latest '
                 f'first.', ''] + MOVIE_TABLE_HEAD
        files[studio_path(studio_id)] = '\n'.join(lines + [movie_line(m, index) for m in movies]) + '\n'
    return files


def render_years(index: Index) -> Dict[str, str]:
    files = {}
    ordered = [y for y in reversed(index.years) if y]
    for year in index.years:
        movies = index.by_year[year]
        nav = [f'[⬅ dataset card]({index.page("README.md")})']
        if year in ordered:
            at = ordered.index(year)
            if at > 0:
                nav.append(f'[‹ {ordered[at - 1]}]({index.page(year_path(ordered[at - 1]))})')
            if at + 1 < len(ordered):
                nav.append(f'[{ordered[at + 1]} ›]({index.page(year_path(ordered[at + 1]))})')
        lines = [f'# Fancaps movies of {year}' if year else '# Fancaps movies of an unknown year', '',
                 ' · '.join(nav), '',
                 f'{len(movies):,} movies, {sum(m["fancaps_image_count"] for m in movies):,} screenshots, in air '
                 f'order.', ''] + MOVIE_TABLE_HEAD
        files[year_path(year)] = '\n'.join(lines + [movie_line(m, index) for m in movies]) + '\n'
    return files


def render_site(tables: Tables, meta: dict) -> Dict[str, str]:
    """Every markdown page of the repository, as ``{path: text}``."""
    index = Index(tables, meta)
    files = {'README.md': render_root(tables, index, meta), 'attention/README.md': render_attention(tables, index)}
    files.update(render_pages(tables, index))
    files.update(render_years(index))
    files.update(render_studios(index))
    for m in index.listed:
        files[movie_path(m['fancaps_movie_id'])] = render_movie(m, index)
    return files
