"""Human-readable pages: the dataset card, a paged list of every show, an attention list, one page per show.

Every function here is a pure function of the tables and of ``meta`` (the timestamp and source revision), so
that a commit can be audited by rendering again from the parquet files it contains and comparing bytes.
"""
import re
from collections import Counter
from typing import Dict, List, Optional

from hfutils.repository.url import hf_hub_repo_file_url
from huggingface_hub import hf_hub_url

from .safety import safe_link_target
from .tables import EVIDENCE, STATUS_ORDER, Tables
from .text import title_year

#: Bumped when the pages change shape, so a run rewrites every page of an older render.
RENDER_VERSION = 6
REVISION = 'main'
LATEST_SHOWS = 30
TOP_STUDIOS = 30
SHOWS_PER_PAGE = 100
ATTENTION_MAX = 500
_COVER_WIDTH = 56
_DETAIL_COVER_WIDTH = 96

STATUS_LABEL = {
    'exact': '✅ exact',
    'partial': '🟡 partial',
    'unresolved': '❓ unresolved',
    'not_on_mal': '🚫 not on MAL',
}
STATUS_MEANING = {
    'exact': 'every episode is mapped and was confirmed by the checks and two independent judges',
    'partial': 'some episodes are exact, the rest could not be proven yet',
    'unresolved': 'nothing could be proven yet; the candidate entries are listed as hints',
    'not_on_mal': 'both judges found no MyAnimeList entry (usually MAL is just late, the show is checked again)',
}


# --- paths and small helpers -------------------------------------------------------------------------
def show_path(bangumi_id: int) -> str:
    return f'shows/{bangumi_id // 1000:03d}/{bangumi_id}.md'


def page_path(number: int) -> str:
    return f'shows/pages/{number:04d}.md'


def year_path(year: Optional[int]) -> str:
    return f'years/{year}.md' if year else 'years/unknown.md'


def studio_path(studio_id: int) -> str:
    return f'studios/{studio_id}.md'


def entry_year(row: dict) -> Optional[int]:
    """The year a MAL entry first aired, else its season year."""
    if row.get('aired_from'):
        return int(row['aired_from'][:4])
    return row.get('year')


def show_year(b: dict, anime: Dict[int, dict]) -> Optional[int]:
    """The year a show is filed under: the earliest year its matched MAL entries first aired, else that of its
    candidates, else a year tag in the Fancaps title, else None."""
    for ids in (b['mal_ids'], b['candidate_mal_ids']):
        years = [y for y in (entry_year(anime[i]) for i in ids) if y]
        if years:
            return min(years)
    return title_year(b['fancaps_title'])


def first_aired(b: dict, anime: Dict[int, dict]) -> str:
    dates = [d for d in (anime[i].get('aired_from') for i in (b['mal_ids'] or b['candidate_mal_ids'])) if d]
    return min(dates) if dates else '9999'


def esc(text: Optional[str]) -> str:
    """Text safe inside a markdown table cell."""
    if text is None:
        return ''
    out = str(text).replace('\\', '\\\\').replace('|', '\\|').replace('\n', ' ').replace('\r', ' ')
    out = out.replace('<', '&lt;').replace('>', '&gt;').replace('[', '\\[').replace(']', '\\]')
    return out.strip()


def link(text: str, url: Optional[str]) -> str:
    """A markdown link. An http(s) target is sanitised, a relative page path is kept, anything else (a
    ``javascript:`` or ``data:`` address, say) is rendered as bare text."""
    if url and not re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:', url):
        target = url
    else:
        target = safe_link_target(url)
    return f'[{esc(text)}]({target})' if target else esc(text)


def anime_title(row: dict) -> str:
    return row.get('title_english') or row.get('title') or f'MAL {row["mal_id"]}'


def anime_facts(row: dict) -> str:
    bits = [row.get('type'), str(row['year']) if row.get('year') else (row.get('aired_from') or '')[:4] or None,
            f'{row["episodes"]} eps' if row.get('episodes') else None]
    return ' · '.join(b for b in bits if b)


def cover_img(row: Optional[dict], index: 'Index', width: int) -> str:
    if not row or not row.get('cover_path'):
        return ''
    img = f'<img src="{index.raw(row["cover_path"])}" width="{width}" alt="cover of MAL {row["mal_id"]}">'
    target = safe_link_target(row['mal_url'])
    return f'<a href="{target}">{img}</a>' if target else img


def mal_episode_url(anime: dict, episode: Optional[dict], number: int) -> str:
    if episode and episode.get('url'):
        return episode['url']
    return f'{anime["mal_url"]}/episode/{number}'


class Index:
    """Lookups over the tables, built once per render."""

    def __init__(self, tables: Tables, meta: dict):
        self.meta = meta
        self.anime = {r['mal_id']: r for r in tables.mal_anime}
        self.mal_ep = {(r['mal_anime_id'], r['mal_episode_id']): r for r in tables.mal_episodes}
        self.episodes: Dict[int, List[dict]] = {}
        for row in tables.episodes:
            self.episodes.setdefault(row['fancaps_bangumi_id'], []).append(row)
        for rows in self.episodes.values():
            rows.sort(key=lambda r: r['position'])
        # the yearbook: shows by year, each year in air order
        self.by_year: Dict[Optional[int], List[dict]] = {}
        for b in tables.bangumi:
            self.by_year.setdefault(show_year(b, self.anime), []).append(b)
        for shows in self.by_year.values():
            shows.sort(key=lambda b: (first_aired(b, self.anime), b['fancaps_bangumi_id']))
        # studios: every show is listed under each studio credited on any of its matched entries
        self.studios: Dict[int, dict] = {}
        for b in tables.bangumi:
            credited = {}
            for mal_id in b['mal_ids']:
                for s in self.anime[mal_id].get('studios') or []:
                    credited.setdefault(s['mal_id'], s)
            for studio_id, s in credited.items():
                self.studios.setdefault(studio_id, dict(id=studio_id, name=s['name'], url=s['url'], shows=[]))
                self.studios[studio_id]['shows'].append(b)
        for studio in self.studios.values():  # a studio's own page lists its latest work first
            studio['shows'].sort(key=lambda b: (first_aired(b, self.anime), b['fancaps_bangumi_id']), reverse=True)
        self.studio_order: List[int] = sorted(
            self.studios, key=lambda i: (-len(self.studios[i]['shows']), self.studios[i]['name'].casefold(), i))
        self.years: List[Optional[int]] = sorted((y for y in self.by_year if y), reverse=True) + (
            [None] if None in self.by_year else [])

    # Every link in a page is absolute. The hub's renderer leaves relative links alone (the browser then resolves
    # them against the address of the single-page app, which leads nowhere) and resolves images against the
    # repository root instead of the file, so no relative form works there.
    def page(self, path: str) -> str:
        """The viewer page of a file of the repository, built by hfutils from the endpoint in use."""
        return hf_hub_repo_file_url(self.meta['repository'], path, 'dataset', REVISION, endpoint=self.meta['endpoint'])

    def raw(self, path: str) -> str:
        """The raw bytes of a file of the repository (for images)."""
        return hf_hub_url(self.meta['repository'], path, repo_type='dataset', revision=REVISION,
                          endpoint=self.meta['endpoint'])


# --- one row per show --------------------------------------------------------------------------------
def _mal_cell(b: dict, index: Index, limit: int = 3) -> str:
    ids = b['mal_ids']
    prefix = ''
    if not ids:
        ids, prefix = b['candidate_mal_ids'], '<i>candidates</i><br>'
    if not ids:
        return '—'
    lines = []
    for mal_id in ids[:limit]:
        row = index.anime[mal_id]
        lines.append(f'{link(anime_title(row), row["mal_url"])} <sub>{esc(anime_facts(row))}</sub>')
    if len(ids) > limit:
        lines.append(f'<i>+{len(ids) - limit} more</i>')
    return prefix + '<br>'.join(lines)


def _show_cover(b: dict, index: Index, width: int = _COVER_WIDTH) -> str:
    for mal_id in b['mal_ids'] or b['candidate_mal_ids']:
        html = cover_img(index.anime[mal_id], index, width)
        if html:
            return html
    return ''


def _episodes_cell(b: dict, index: Index) -> str:
    known = [index.anime[i].get('episodes') for i in b['mal_ids']]
    mal = sum(k for k in known if k) if known and all(known) else None
    return f'{b["fancaps_episode_count"]} / {mal if mal is not None else "?"}'


def show_row(b: dict, index: Index) -> str:
    cells = [
        _show_cover(b, index),
        f'{link(b["fancaps_title"], b["fancaps_url"])}<br><sub>Fancaps {b["fancaps_bangumi_id"]}</sub>',
        _mal_cell(b, index),
        _episodes_cell(b, index),
        STATUS_LABEL[b['status']],
        link('details', index.page(show_path(b['fancaps_bangumi_id']))),
    ]
    return '| ' + ' | '.join(cells) + ' |'


SHOW_TABLE_HEAD = ['| | Fancaps | MyAnimeList | Episodes (Fancaps / MAL) | Status | |', '|:--:|:--|:--|:--:|:--|:--|']


def _counts_cells(shows: List[dict]) -> str:
    """Shows, exact shows, the rest, episodes and exact episodes of a group of shows, as table cells."""
    episodes, exact_eps = sum(b['fancaps_episode_count'] for b in shows), sum(b['exact_episodes'] for b in shows)
    exact = sum(1 for b in shows if b['status'] == 'exact')
    return (f'{len(shows):,} | {exact:,} | {len(shows) - exact:,} | {episodes:,} | '
            f'{exact_eps:,} ({_pct(exact_eps, episodes)})')


def _active_years(shows: List[dict], anime: Dict[int, dict]) -> str:
    years = [y for y in (show_year(b, anime) for b in shows) if y]
    if not years:
        return ''
    return str(min(years)) if min(years) == max(years) else f'{min(years)}–{max(years)}'


# --- counts ------------------------------------------------------------------------------------------
def summarize(tables: Tables) -> dict:
    anime = {r['mal_id']: r for r in tables.mal_anime}
    studio_ids = {s['mal_id'] for b in tables.bangumi for i in b['mal_ids']
                  for s in anime[i].get('studios') or []}
    shows = Counter(b['status'] for b in tables.bangumi)
    episodes = Counter(e['status'] for e in tables.episodes)
    evidence = Counter(e['evidence'] for e in tables.episodes if e['status'] == 'exact')
    return dict(
        shows=len(tables.bangumi), episodes=len(tables.episodes), shows_by_status=dict(shows),
        episodes_by_status=dict(episodes), evidence=dict(evidence), mal_anime=len(tables.mal_anime),
        mal_episodes=len(tables.mal_episodes), covers=sum(1 for r in tables.mal_anime if r['cover_path']),
        studios=len(studio_ids),
        images=sum(b['fancaps_image_count'] for b in tables.bangumi))


def _size_tag(n: int) -> str:
    for limit, tag in ((1000, 'n<1K'), (10000, '1K<n<10K'), (100000, '10K<n<100K'), (1000000, '100K<n<1M')):
        if n < limit:
            return tag
    return 'n>1M'


def _pct(part: int, whole: int) -> str:
    return f'{100 * part / whole:.1f}%' if whole else '–'


# --- pages -------------------------------------------------------------------------------------------
def render_root(tables: Tables, index: Index, meta: dict) -> str:
    s = summarize(tables)
    lines = [
        '---', 'license: other', 'language:', '- en', '- ja', 'tags:', '- anime', '- myanimelist', '- fancaps',
        '- entity-matching', 'size_categories:', f'- {_size_tag(s["episodes"])}', 'source_datasets:',
        f'- {meta["source_repo"]}', '---', '',
        '# Fancaps ⇄ MyAnimeList id mapping', '',
        'Every anime show and episode of [Fancaps](https://fancaps.net/) matched, exactly, to its '
        '[MyAnimeList](https://myanimelist.net/) entry and episode. Fancaps knows shows by its own ids and '
        'episodes by their position in a show; MyAnimeList splits seasons, split cours, OVAs and specials into '
        'separate entries that number their own episodes. The tables here say which is which, and nothing in '
        'them is a guess: what could not be proven stays marked as such and is looked at again every week.', '',
        '## At a glance', '',
        '| | shows | episodes |', '|:--|--:|--:|',
    ]
    for status in STATUS_ORDER:
        n_show = s['shows_by_status'].get(status, 0)
        n_ep = s['episodes_by_status'].get(status, 0) if status != 'partial' else None
        lines.append(f'| {STATUS_LABEL[status]} | {n_show:,} ({_pct(n_show, s["shows"])}) | '
                     + (f'{n_ep:,} ({_pct(n_ep, s["episodes"])})' if n_ep is not None else '') + ' |')
    lines += [
        f'| **total** | **{s["shows"]:,}** | **{s["episodes"]:,}** |', '',
        f'{s["mal_anime"]:,} MyAnimeList entries are referenced, with {s["covers"]:,} covers stored in this '
        f'repository. The source is the dataset `{meta["source_repo"]}` '
        f'at revision `{meta["source_revision"][:8]}`, which lists {meta["source_shows"]:,} shows; this snapshot '
        f'covers {s["shows"]:,} of them ({_pct(s["shows"], meta["source_shows"])}). Generated {meta["generated_at"]}.',
        '',
        '## Latest shows', '',
        f'The {min(LATEST_SHOWS, s["shows"])} newest shows by Fancaps id. Every show, with every episode, is '
        f'under [all shows]({index.page("shows/README.md")}); the ones still waiting for a proof are under '
        f'[needs attention]({index.page("attention/README.md")}).', '',
    ] + SHOW_TABLE_HEAD
    for b in tables.bangumi[:LATEST_SHOWS]:
        lines.append(show_row(b, index))
    lines += ['', '## Yearbook', '',
              'Every show filed under the year its earliest matched MyAnimeList entry first aired (a show with no '
              'match yet is filed under its candidates, or under the year in its Fancaps title). A year opens a '
              'page with all of its shows, in air order, in the same form as the table above.', '',
              '| Year | Shows | ✅ Exact | Not fully exact | Episodes | Exact episodes | 📷 Screenshots | |',
              '|:--|--:|--:|--:|--:|--:|--:|:--|']
    for year in index.years:
        shows = index.by_year[year]
        lines.append(f'| **{year or "Unknown"}** | {_counts_cells(shows)} | '
                     f'{sum(b["fancaps_image_count"] for b in shows):,} | '
                     f'{link("details", index.page(year_path(year)))} |')
    lines += ['', '## Studios', '',
              f'The {min(TOP_STUDIOS, len(index.studio_order))} studios with the most shows, of '
              f'{len(index.studio_order):,}. A show is listed under every studio credited on any of its matched '
              f'MyAnimeList entries. All of them are on [the studio index]({index.page("studios/README.md")}); a '
              f'studio opens a page with all of its shows, latest first, in the same form as the table above.', '']
    lines += _studio_table(index, index.studio_order[:TOP_STUDIOS])
    lines += ['', '## Browse', '',
              f'- [All shows]({index.page("shows/README.md")}), newest first, a hundred to a page',
              f'- [Studios]({index.page("studios/README.md")}): every studio with its shows',
              f'- [Needs attention]({index.page("attention/README.md")}): partial, unresolved and not-on-MAL shows', '',
              '## Tables', '',
              '| file | one row per | key columns |', '|:--|:--|:--|',
              '| `bangumi.parquet` | Fancaps show | `fancaps_bangumi_id`, `status`, `mal_ids`, `candidate_mal_ids` |',
              '| `episodes.parquet` | Fancaps episode | `fancaps_episode_id`, `status`, `mal_pairs` '
              '(list of `(anime_id, episode_id)`), `evidence` |',
              '| `mal_anime.parquet` | referenced MAL entry | `mal_id`, `title`, `type`, `cover_path` |',
              '| `mal_episodes.parquet` | episode of those entries | `mal_anime_id`, `mal_episode_id`, `title` |', '',
              'A show maps to `mal_ids`, usually one entry and several where MyAnimeList splits a franchise, none '
              'where MyAnimeList has no entry. An episode maps to `mal_pairs`: one `(anime_id, episode_id)` '
              'normally, two for an upload that holds two episodes, `(anime_id, null)` when the show is on '
              'MyAnimeList but that episode is not, and an empty list when the episode is `unresolved` or '
              '`not_on_mal`. `episode_id` is the episode number inside its MyAnimeList entry.', '',
              '```python', 'import pandas as pd', 'from huggingface_hub import hf_hub_download', '',
              f'path = hf_hub_download("{meta["repository"]}", "episodes.parquet", repo_type="dataset")',
              'episodes = pd.read_parquet(path)',
              'exact = episodes[episodes["status"] == "exact"]', '```', '',
              '## Statuses', '', '| status | meaning |', '|:--|:--|']
    for status in STATUS_ORDER:
        lines.append(f'| {STATUS_LABEL[status]} | {STATUS_MEANING[status]} |')
    lines += ['',
              '`not_on_mal`, `unresolved` and `(anime_id, null)` are observations at the time of the check, not '
              'facts: a new show often is not on MyAnimeList yet, and an airing show gets its episode list '
              'week by week. They carry `checked_at` and are rechecked by every run.', '',
              '## How an answer becomes exact', '',
              '1. A deterministic rule decides only what is beyond doubt: exactly one MyAnimeList entry carries the '
              'Fancaps title (up to case and punctuation), its year fits and its episode count fits exactly.',
              '2. For the rest, two independently prompted language models search and answer. They never see each '
              'other\'s answer, and each only gets the code\'s findings about its own answer to correct it once.',
              '3. Every episode mapping is checked by code: ids must come from what the judges were shown, '
              'episode numbers must exist, titled episodes must match the MyAnimeList title, specials must sit '
              'where their air date allows, and the screenshot count (Fancaps takes a frame about every two '
              'seconds, so the count is the length of the episode) must fit the MyAnimeList length.',
              '4. An episode is `exact` only where both judges agree and the checks pass.',
              '5. What the judges cannot settle is reviewed by hand (frames of the episodes, official episode lists, '
              'the MyAnimeList site), and so is every MAL episode that two Fancaps shows claim at once; such a claim '
              'is never kept unchecked.', '',
              '`evidence` says what backs an exact episode beyond that agreement:', '',
              '| evidence | exact episodes | meaning |', '|:--|--:|:--|']
    meaning = {'title': 'the episode name matches the MyAnimeList title',
               'label': 'the Fancaps label number is the MyAnimeList episode number',
               'duration': 'the screenshot count matches the MyAnimeList length',
               'consensus': 'two judges agree and the checks pass, nothing objective beyond that',
               'reviewed': 'reviewed by hand: frames, the official episode lists, the MyAnimeList site and the '
                           'running times were compared'}
    for name in EVIDENCE:
        lines.append(f'| `{name}` | {s["evidence"].get(name, 0):,} | {meaning[name]} |')
    return '\n'.join(lines) + '\n'


def _studio_links(entry: dict, index: Index) -> str:
    """The studios of an entry, each linking to its page here."""
    return ', '.join(link(s['name'], index.page(studio_path(s['mal_id']))) for s in entry.get('studios') or []
                     if s['mal_id'] in index.studios)


def render_show(b: dict, index: Index) -> str:
    lines = [f'# {esc(b["fancaps_title"])}', '',
             f'[⬅ all shows]({index.page("shows/README.md")}) · [dataset card]({index.page("README.md")}) · '
             f'[Fancaps]({b["fancaps_url"]})', '',
             f'**{STATUS_LABEL[b["status"]]}** · {b["fancaps_episode_count"]} episodes on Fancaps '
             f'({b["fancaps_image_count"]:,} screenshots) · {b["exact_episodes"]} exact, '
             f'{b["unresolved_episodes"]} unresolved, {b["not_on_mal_episodes"]} not on MAL · '
             f'checked {b["checked_at"]} · method `{b["method"]}`']
    if b.get('note'):
        lines += ['', f'> {esc(b["note"])}']
    lines += ['', '## MyAnimeList entries', '']
    entries = [(i, 'matched') for i in b['mal_ids']] + [(i, 'candidate') for i in b['candidate_mal_ids']]
    if entries:
        lines += ['| | entry | facts | studios | aired | MAL status | role |', '|:--:|:--|:--|:--|:--|:--|:--|']
        for mal_id, role in entries:
            row = index.anime[mal_id]
            aired = ' → '.join(x for x in (row.get('aired_from'), row.get('aired_to')) if x)
            lines.append(f'| {cover_img(row, index, _DETAIL_COVER_WIDTH)} | '
                         f'{link(anime_title(row), row["mal_url"])}<br><sub>MAL {mal_id}</sub> | '
                         f'{esc(anime_facts(row))} | {_studio_links(row, index)} | {esc(aired)} | '
                         f'{esc(row.get("status"))} | {role} |')
    else:
        lines.append('MyAnimeList has no entry for this show (yet).')
    lines += ['', '## Episodes']
    rows = index.episodes.get(b['fancaps_bangumi_id'], [])
    # One subsection per MAL entry, so the entry is named once and its table only holds the episodes. An episode
    # sits under the entry of its first pair; episodes without a pair (unresolved, not on MAL) come last.
    groups: Dict[int, List[dict]] = {}
    unmapped: List[dict] = []
    for e in rows:
        if e['mal_pairs']:
            groups.setdefault(e['mal_pairs'][0]['anime_id'], []).append(e)
        else:
            unmapped.append(e)
    for mal_id in list(b['mal_ids']) + [i for i in groups if i not in b['mal_ids']]:
        if mal_id not in groups:
            continue
        entry = index.anime[mal_id]
        lines += ['', f'### {link(anime_title(entry), entry["mal_url"])} <sub>MAL {mal_id} · '
                      f'{esc(anime_facts(entry))}</sub>', '',
                  '| # | Fancaps episode | 📷 | MAL episode | status | evidence |', '|--:|:--|--:|:--|:--|:--|']
        for e in groups[mal_id]:
            cells = [_mal_episode_cell(pair, mal_id, index) for pair in e['mal_pairs']]
            lines.append(f'| {e["position"]} | {link(e["fancaps_title"], e["fancaps_url"])} | '
                         f'{e["image_count"] if e["image_count"] is not None else ""} | '
                         f'{"<br>".join(cells)} | {STATUS_LABEL[e["status"]]} | {esc(e["evidence"])} |')
    if unmapped:
        lines += ['', '### Not mapped yet', '',
                  'These episodes are unresolved or not on MyAnimeList; they are checked again on every run.', '',
                  '| # | Fancaps episode | 📷 | status | note |', '|--:|:--|--:|:--|:--|']
        for e in unmapped:
            lines.append(f'| {e["position"]} | {link(e["fancaps_title"], e["fancaps_url"])} | '
                         f'{e["image_count"] if e["image_count"] is not None else ""} | '
                         f'{STATUS_LABEL[e["status"]]} | {esc(e.get("note"))} |')
    return '\n'.join(lines) + '\n'


def _mal_episode_cell(pair: dict, section_id: int, index: Index) -> str:
    """The MAL episode of one pair. Inside the entry's own section the entry is not repeated; a pair that
    belongs to another entry (an upload that spans two) names its entry."""
    entry = index.anime[pair['anime_id']]
    k = pair['episode_id']
    if k is None:
        text = '<i>no MAL episode</i>'
    else:
        detail = index.mal_ep.get((pair['anime_id'], k))
        name = f'#{k} {detail["title"]}' if detail and detail.get('title') else f'#{k}'
        text = link(name, mal_episode_url(entry, detail, k))
    if pair['anime_id'] == section_id:
        return text
    return f'{link(anime_title(entry), entry["mal_url"])} {text}'


def render_pages(tables: Tables, index: Index) -> Dict[str, str]:
    """``shows/README.md`` and the numbered pages under ``shows/pages``."""
    shows = tables.bangumi
    pages = [shows[i:i + SHOWS_PER_PAGE] for i in range(0, len(shows), SHOWS_PER_PAGE)]
    files = {}
    root = 'shows/README.md'
    counts = Counter(b['status'] for b in shows)
    lines = ['# All shows', '',
             f'[⬅ dataset card]({index.page("README.md")}) · '
             f'[needs attention]({index.page("attention/README.md")})', '',
             f'{len(shows):,} shows, newest first, {SHOWS_PER_PAGE} to a page. '
             + ', '.join(f'{STATUS_LABEL[s]} {counts.get(s, 0):,}' for s in STATUS_ORDER) + '.', '',
             '| page | Fancaps ids | shows |', '|--:|:--|--:|']
    for number, page in enumerate(pages, 1):
        lines.append(f'| {link(str(number), index.page(page_path(number)))} | '
                     f'{page[0]["fancaps_bangumi_id"]} down to {page[-1]["fancaps_bangumi_id"]} | {len(page)} |')
    files[root] = '\n'.join(lines) + '\n'
    for number, page in enumerate(pages, 1):
        src = page_path(number)
        nav = [f'[⬅ all shows]({index.page(root)})']
        if number > 1:
            nav.append(f'[‹ page {number - 1}]({index.page(page_path(number - 1))})')
        if number < len(pages):
            nav.append(f'[page {number + 1} ›]({index.page(page_path(number + 1))})')
        body = [f'# Shows, page {number} of {len(pages)}', '', ' · '.join(nav), ''] + SHOW_TABLE_HEAD
        body += [show_row(b, index) for b in page]
        files[src] = '\n'.join(body) + '\n'
    return files


def render_attention(tables: Tables, index: Index) -> str:
    todo = [b for b in tables.bangumi if b['status'] != 'exact']
    lines = ['# Needs attention', '',
             f'[⬅ dataset card]({index.page("README.md")}) · [all shows]({index.page("shows/README.md")})', '',
             f'{len(todo):,} shows are not fully exact. They are checked again on every run; MyAnimeList may simply '
             f'not have caught up. Newest first'
             + (f', the newest {ATTENTION_MAX} of them' if len(todo) > ATTENTION_MAX else '') + '.', '']
    if not todo:
        return '\n'.join(lines + ['Nothing is waiting.']) + '\n'
    lines += ['| | Fancaps | MyAnimeList | exact / total | Status | why | |', '|:--:|:--|:--|:--:|:--|:--|:--|']
    for b in todo[:ATTENTION_MAX]:
        reasons = Counter(e['note'] for e in index.episodes.get(b['fancaps_bangumi_id'], [])
                          if e['status'] == 'unresolved' and e.get('note'))
        why = b.get('note') or (reasons.most_common(1)[0][0] if reasons else '')
        lines.append('| ' + ' | '.join([
            _show_cover(b, index),
            f'{link(b["fancaps_title"], b["fancaps_url"])}<br><sub>Fancaps {b["fancaps_bangumi_id"]}</sub>',
            _mal_cell(b, index), f'{b["exact_episodes"]} / {b["fancaps_episode_count"]}', STATUS_LABEL[b['status']],
            esc(why)[:160], link('details', index.page(show_path(b['fancaps_bangumi_id'])))]) + ' |')
    return '\n'.join(lines) + '\n'


def _studio_table(index: Index, studio_ids: List[int]) -> List[str]:
    lines = ['| Studio | Shows | ✅ Exact | Not fully exact | Episodes | Exact episodes | Active | |',
             '|:--|--:|--:|--:|--:|--:|:--|:--|']
    for studio_id in studio_ids:
        studio = index.studios[studio_id]
        lines.append(f'| {link(studio["name"], studio["url"])} | {_counts_cells(studio["shows"])} | '
                     f'{_active_years(studio["shows"], index.anime)} | '
                     f'{link("details", index.page(studio_path(studio_id)))} |')
    return lines


def render_studios(index: Index) -> Dict[str, str]:
    """``studios/README.md`` with every studio, and one page per studio in the form of the latest shows table."""
    files = {}
    root = 'studios/README.md'
    files[root] = '\n'.join(
        ['# Studios', '', f'[⬅ dataset card]({index.page("README.md")})', '',
         f'{len(index.studio_order):,} studios, the one with the most shows first. A show is listed under every '
         f'studio credited on any of its matched MyAnimeList entries; shows that are not matched yet have no studio.',
         ''] + _studio_table(index, index.studio_order)) + '\n'
    for studio_id in index.studio_order:
        studio = index.studios[studio_id]
        shows = studio['shows']
        counts = Counter(b['status'] for b in shows)
        episodes, exact_eps = sum(b['fancaps_episode_count'] for b in shows), sum(b['exact_episodes'] for b in shows)
        lines = [f'# {esc(studio["name"])}', '',
                 f'[⬅ dataset card]({index.page("README.md")}) · [all studios]({index.page(root)}) · '
                 f'[on MyAnimeList]({safe_link_target(studio["url"]) or index.page(root)})', '',
                 f'{len(shows):,} shows, {episodes:,} episodes ({exact_eps:,} exact), latest first. '
                 + ', '.join(f'{STATUS_LABEL[s]} {counts.get(s, 0):,}' for s in STATUS_ORDER) + '.', ''
                 ] + SHOW_TABLE_HEAD
        lines += [show_row(b, index) for b in shows]
        files[studio_path(studio_id)] = '\n'.join(lines) + '\n'
    return files


def render_years(index: Index) -> Dict[str, str]:
    """One page per year of the yearbook, in the form of the latest shows table."""
    files = {}
    ordered = [y for y in reversed(index.years) if y]  # oldest first
    for year in index.years:
        shows = index.by_year[year]
        src = year_path(year)
        nav = [f'[⬅ dataset card]({index.page("README.md")})']
        if year in ordered:
            at = ordered.index(year)
            if at > 0:
                nav.append(f'[‹ {ordered[at - 1]}]({index.page(year_path(ordered[at - 1]))})')
            if at + 1 < len(ordered):
                nav.append(f'[{ordered[at + 1]} ›]({index.page(year_path(ordered[at + 1]))})')
        counts = Counter(b['status'] for b in shows)
        episodes, exact_eps = sum(b['fancaps_episode_count'] for b in shows), sum(b['exact_episodes'] for b in shows)
        lines = [f'# Fancaps shows of {year}' if year else '# Fancaps shows of an unknown year', '',
                 ' · '.join(nav), '',
                 f'{len(shows):,} shows, {episodes:,} episodes ({exact_eps:,} exact), in air order. '
                 + ', '.join(f'{STATUS_LABEL[s]} {counts.get(s, 0):,}' for s in STATUS_ORDER) + '.', ''
                 ] + SHOW_TABLE_HEAD
        lines += [show_row(b, index) for b in shows]
        files[src] = '\n'.join(lines) + '\n'
    return files


def render_site(tables: Tables, meta: dict) -> Dict[str, str]:
    """Every markdown page of the repository, as ``{path: text}``."""
    index = Index(tables, meta)
    files = {'README.md': render_root(tables, index, meta), 'attention/README.md': render_attention(tables, index)}
    files.update(render_pages(tables, index))
    files.update(render_years(index))
    files.update(render_studios(index))
    for b in tables.bangumi:
        files[show_path(b['fancaps_bangumi_id'])] = render_show(b, index)
    return files
