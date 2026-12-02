"""Verdicts reviewed by hand, kept in ``reviewed.json`` next to this module.

The judges leave the hard cases open on purpose. Each of those is then reviewed by hand: frames of the gallery
are looked at to tell which film it is (a live action remake, a different studio's version of the same tale),
the MyAnimeList site itself is searched, AniList is consulted for an entry without a MyAnimeList id, and the
screenshot count is compared with the running times. The outcome is written here with its evidence, and the
index takes it as the verdict of the movie instead of asking the judges::

    match       the movie maps to ``mal_ids``, in the order of the film; it is taken in and read
    not_on_mal  an animated film MyAnimeList does not list; skipped, and asked of the judges again after
                ``full_recheck_days`` in case MyAnimeList added it (only an agreeing match replaces it)
    not_anime   live action or otherwise not animation; skipped for good and left out of the MAL match

A review applies only while the Fancaps title is the one that was reviewed; a renamed movie is decided again.
"""
import json
import os
from typing import Dict, Optional

KINDS = ('match', 'not_on_mal', 'not_anime')
#: Ledger reasons of reviewed verdicts.
REASONS = {'match': 'reviewed', 'not_on_mal': 'reviewed_not_on_mal', 'not_anime': 'not_anime'}
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), 'reviewed.json')


def load_reviews(path: str = DEFAULT_PATH) -> Dict[int, dict]:
    """``{movie id: review}``, checked for shape; a malformed file is an error, never ignored."""
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    reviews = {}
    for key, r in raw.items():
        kind, ids = r.get('verdict'), r.get('mal_ids')
        if kind not in KINDS or not isinstance(ids, list) or not all(isinstance(i, int) and i > 0 for i in ids):
            raise ValueError(f'review of movie {key} is malformed: {r}')
        if (kind == 'match') != bool(ids) or len(set(ids)) != len(ids):
            raise ValueError(f'review of movie {key}: verdict {kind} with mal_ids {ids}')
        if not r.get('title') or not r.get('evidence') or not r.get('reviewed_at'):
            raise ValueError(f'review of movie {key} lacks its title, evidence or date')
        reviews[int(key)] = r
    return reviews


def review_for(reviews: Dict[int, dict], movie_id: int, title: str) -> Optional[dict]:
    """The review of a movie, when it was made for the title the site lists now."""
    r = reviews.get(movie_id)
    return r if r is not None and r['title'] == title else None


def applied(entry: Optional[dict], review: dict) -> bool:
    """Whether a ledger entry already carries this review."""
    return bool(entry) and entry.get('method') == 'reviewed' and entry.get('reviewed_at') == review['reviewed_at'] \
        and entry.get('reason') == REASONS[review['verdict']] and entry.get('mal_ids') == review['mal_ids']


def ledger_fields(review: dict) -> dict:
    """The verdict fields a review writes into a ledger entry."""
    return dict(verdict='include' if review['verdict'] == 'match' else 'skip', reason=REASONS[review['verdict']],
                method='reviewed', mal_ids=list(review['mal_ids']), candidate_mal_ids=[],
                reviewed_at=review['reviewed_at'], review_note=review.get('note'), tools=0)
