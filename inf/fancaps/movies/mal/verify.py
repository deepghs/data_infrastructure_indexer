"""From a verdict of the movies index to a row of the movies MAL match.

The index already decided, with a rule or with two independently prompted judges, which MyAnimeList entries a
movie maps to. This step does not ask a model again: it reads the full MyAnimeList entries, checks the verdict
against them with code, and says what backs it. An answer is ``exact`` only when the index took the movie in
and the checks pass; everything else is stated as it is, never guessed:

``exact``       the movie maps to ``mal_ids`` (the entries of the index) and nothing contradicts it
``unresolved``  the index left it open, or the checks found a problem; ``candidate_mal_ids`` are hints
``not_on_mal``  the index found no MyAnimeList entry (usually MAL is just late; the index decides again)

``evidence`` says what backs an exact movie: ``title`` (an entry carries the title nearly verbatim and its year
fits the year in the title), ``duration`` (the screenshot count matches the MyAnimeList running time, at about
two screenshots a second), ``consensus`` (two judges agree and the checks pass, nothing objective beyond), or
``reviewed`` (the movie was reviewed by hand, see :mod:`inf.fancaps.movies.review`; the evidence of the review
is in the code repository). A movie reviewed as not anime (live action) gets no row at all.
"""
import hashlib
import json
from typing import Dict, List, Optional

from inf.fancaps.mal.text import all_titles, base_title, similarity
from inf.fancaps.movies.judge import RULE_SIMILARITY, movie_year, strip_year
from inf.fancaps.movies.site import SHOTS_PER_SECOND
from .tables import PIPELINE_VERSION

#: A gallery within these bounds of the MyAnimeList running time counts as the length being right.
DURATION_FIT = (0.85, 1.15)
LENGTH_OK = (0.7, 1.3)


def input_hash(entry: dict) -> str:
    """Hash of what a row is computed from, so a changed verdict of the index is visible in the table."""
    key = [entry['title'], entry['url'], entry['verdict'], entry['reason'], entry['method'],
           entry['mal_ids'], entry['candidate_mal_ids'], entry.get('rows') or 0, entry.get('review_note')]
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode('utf-8')).hexdigest()[:16]


def needed_ids(entry: dict) -> List[int]:
    """The MAL entries a verdict points to: the matched ones, or the candidates of an unsettled movie."""
    if entry['verdict'] == 'include':
        return list(entry['mal_ids'])
    if entry['verdict'] == 'pending':
        return list(entry['candidate_mal_ids'])
    return []


def titles_of(row: dict) -> List[str]:
    return all_titles(dict(title=row.get('title'), english=row.get('title_english'),
                           japanese=row.get('title_japanese'), synonyms=row.get('title_synonyms')))


def row_year(row: dict) -> Optional[int]:
    return int(row['aired_from'][:4]) if row.get('aired_from') else row.get('year')


def length_ratio(images: int, rows: List[dict]) -> Optional[float]:
    """Screenshot-derived running time over the MyAnimeList running time of all the entries."""
    if not images:
        return None
    total = 0
    for r in rows:
        if not r.get('duration_sec'):
            return None
        total += r['duration_sec'] * max(r.get('episodes') or 1, 1)
    return (images / SHOTS_PER_SECOND) / total


def length_label(ratio: Optional[float]) -> Optional[str]:
    if ratio is None:
        return None
    return 'ok' if LENGTH_OK[0] <= ratio <= LENGTH_OK[1] else ('short' if ratio < LENGTH_OK[0] else 'long')


def problems_of(title: str, rows: List[dict]) -> List[str]:
    """What contradicts a taken-in movie: a title far from every entry, a year that fits none of them."""
    plain = strip_year(title)
    best = max((max(similarity(plain, t), similarity(base_title(plain), t)) for r in rows for t in titles_of(r)),
               default=0.0)
    problems = []
    if best < 0.45:
        problems.append(f'low title similarity {best:.2f}')
    year = movie_year(title)
    years = [y for y in (row_year(r) for r in rows) if y]
    if year and years and min(abs(y - year) for y in years) > 1:
        problems.append(f'year {year} fits none of the entries ({years})')
    return problems


def title_evidence(title: str, rows: List[dict]) -> bool:
    """An entry carries the title nearly verbatim and its year fits the year in the title."""
    year = movie_year(title)
    if year is None:
        return False
    plain = strip_year(title)
    return any(max((similarity(plain, t) for t in titles_of(r)), default=0.0) >= RULE_SIMILARITY
               and row_year(r) is not None and abs(row_year(r) - year) <= 1 for r in rows)


def movie_row(movie_id: int, entry: dict, anime: Dict[int, dict]) -> Optional[dict]:
    """The row of one movie, a pure function of its ledger entry and of the MAL rows it points to; None for a
    movie reviewed as not anime, which is left out.

    Raises ``KeyError`` when a referenced entry is not in ``anime``.
    """
    if entry['reason'] == 'not_anime':
        return None
    images = entry.get('rows') or 0
    row = dict(
        fancaps_movie_id=movie_id, fancaps_title=entry['title'], fancaps_url=entry['url'],
        fancaps_image_count=images, status='not_on_mal', method=entry['method'], index_reason=entry['reason'],
        mal_ids=[], candidate_mal_ids=[], evidence=None, length=None, duration_ratio=None, note=None,
        input_hash=input_hash(entry), pipeline_version=PIPELINE_VERSION, index_checked_at=entry['checked_at'])
    verdict = entry['verdict']
    if verdict == 'skip':
        row['note'] = ('reviewed by hand: MyAnimeList has no entry for this film' if entry['method'] == 'reviewed'
                       else f'the index found no MyAnimeList entry ({entry["reason"]})')
        return row
    if verdict == 'pending':
        row.update(status='unresolved', candidate_mal_ids=[i for i in entry['candidate_mal_ids'] if i in anime],
                   note=f'the index could not settle it ({entry["reason"]})'[:200])
        return row
    ids = entry['mal_ids']
    rows = [anime[i] for i in ids]
    ratio = length_ratio(images, rows)
    row.update(duration_ratio=ratio, length=length_label(ratio))
    if entry['method'] == 'reviewed':  # the review weighed title, year and length already, with the frames
        row.update(status='exact', mal_ids=list(ids), evidence='reviewed', note=entry.get('review_note'))
        return row
    problems = problems_of(entry['title'], rows)
    if problems:
        row.update(status='unresolved', candidate_mal_ids=list(ids), note=f'check failed: {problems[0]}'[:200])
        return row
    if title_evidence(entry['title'], rows):
        evidence = 'title'
    elif ratio is not None and DURATION_FIT[0] <= ratio <= DURATION_FIT[1]:
        evidence = 'duration'
    else:
        evidence = 'consensus'
    row.update(status='exact', mal_ids=list(ids), evidence=evidence)
    return row
