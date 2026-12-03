"""No MyAnimeList entry may be claimed as exact by two Fancaps movies, unless that is proven.

Two movies mapping to one entry are fine in two cases: the same movie uploaded twice (same title without the year,
same entries and galleries of the same length, since remakes share their titles), or both reviewed by hand (two
parts of one entry, say). Any other shared claim is taken back from
the movies that were not reviewed; they become ``unresolved`` with a note naming the other movie, for review.
"""
from collections import defaultdict
from typing import Dict, List

from inf.fancaps.mal.text import normalize
from inf.fancaps.movies.judge import strip_year


def _same_upload(a: dict, b: dict) -> bool:
    n, m = a.get('fancaps_image_count') or 0, b.get('fancaps_image_count') or 0
    return set(a['mal_ids']) == set(b['mal_ids']) and n > 0 and abs(n - m) <= 0.02 * max(n, m) and \
        normalize(strip_year(a['fancaps_title'])) == normalize(strip_year(b['fancaps_title']))


def resolve_conflicts(rows: Dict[int, dict]) -> Dict[int, dict]:
    """``rows`` (movie id -> row) with conflicting claims taken back; the input is not changed."""
    holders: Dict[int, List[int]] = defaultdict(list)
    for movie_id, row in rows.items():
        if row['status'] == 'exact':
            for mal_id in row['mal_ids']:
                holders[mal_id].append(movie_id)
    out = dict(rows)
    for mal_id, movie_ids in sorted(holders.items()):
        if len(movie_ids) < 2:
            continue
        for movie_id in movie_ids:
            row = rows[movie_id]
            if row['method'] == 'reviewed':
                continue
            others = [o for o in movie_ids if o != movie_id and not _same_upload(row, rows[o])]
            if not others or out[movie_id]['status'] != 'exact':
                continue
            other = rows[others[0]]
            out[movie_id] = dict(row, status='unresolved', mal_ids=[], candidate_mal_ids=list(row['mal_ids']),
                                 evidence=None,
                                 note=f'MAL {mal_id} is also claimed by movie {other["fancaps_movie_id"]} '
                                      f'({other["fancaps_title"]}); waiting for review'[:200])
    return out
