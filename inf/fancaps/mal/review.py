"""Matches reviewed by hand, kept in ``reviewed.json`` next to this module.

What the rule and the judges cannot settle beyond doubt is reviewed by hand: frames of the episodes are looked
at (which version, which season, title cards, the characters of a special), the official episode lists are read
(Wikipedia, the broadcaster), the MyAnimeList site itself is searched, and screenshot counts are compared with
running times where the show is sampled by time. The outcome is written here with its evidence, per episode, and
the match takes it instead of asking the judges::

    {"<bangumi id>": {
        "title": Fancaps title at review time,
        "verdict": "match" | "not_on_mal",
        "episode_ids": [Fancaps episode ids, in the order of the show at review time],
        "episodes": [{"pairs": [[mal_anime_id, mal_episode_id or null], ...], "note": optional}, ...],
        "evidence": "...", "reviewed_at": "YYYY-MM-DD"}}

``episodes`` is aligned with ``episode_ids``. Several Fancaps episodes may share one MAL episode (a film or an
episode uploaded in parts, noted as such), and one Fancaps episode may hold several (a merged upload). A review
applies only while the show lists exactly the reviewed episodes: a new or removed episode sends the show back
through the normal match, so nothing is carried over to an episode nobody looked at.
"""
import json
import os
from typing import Dict, List, Optional

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), 'reviewed.json')
VERDICTS = ('match', 'not_on_mal')


def load_reviews(path: str = DEFAULT_PATH) -> Dict[int, dict]:
    """``{bangumi id: review}``, checked for shape; a malformed file is an error, never ignored."""
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    reviews = {}
    for key, r in raw.items():
        where = f'review of show {key}'
        if r.get('verdict') not in VERDICTS or not r.get('title') or not r.get('evidence') \
                or not r.get('reviewed_at'):
            raise ValueError(f'{where} lacks its verdict, title, evidence or date')
        ids, eps = r.get('episode_ids'), r.get('episodes')
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError(f'{where}: episode_ids must be distinct and not empty')
        if r['verdict'] == 'match':
            if not isinstance(eps, list) or len(eps) != len(ids):
                raise ValueError(f'{where}: episodes must be aligned with episode_ids')
            for e in eps:
                pairs = e.get('pairs')
                if not isinstance(pairs, list) or not pairs or not all(
                        isinstance(p, list) and len(p) == 2 and isinstance(p[0], int) and p[0] > 0
                        and (p[1] is None or (isinstance(p[1], int) and p[1] >= 0)) for p in pairs):
                    raise ValueError(f'{where}: malformed pairs {pairs}')
        reviews[int(key)] = r
    return reviews


def review_for(reviews: Dict[int, dict], show: dict) -> Optional[dict]:
    """The review of a show, when the show still lists exactly the reviewed episodes."""
    r = reviews.get(show['id'])
    if r is None or [e['id'] for e in show['episodes']] != r['episode_ids']:
        return None
    return r


def applied(row: Optional[dict], review: dict) -> bool:
    """Whether a bangumi row already carries this review."""
    return bool(row) and row.get('method') == 'reviewed' and row.get('reviewed_at') == review['reviewed_at']


def overridden(row: Optional[dict], review: dict) -> bool:
    """Whether the judges found a MyAnimeList entry after a review that found none (see :func:`outcome`)."""
    return bool(row) and row.get('method') != 'reviewed' and (row.get('note') or '').startswith(
        f'MyAnimeList added the show after the review of {review["reviewed_at"]}')


def mal_ids_of(review: dict) -> List[int]:
    ids: List[int] = []
    for e in review.get('episodes') or []:
        for a, _ in e['pairs']:
            if a not in ids:
                ids.append(a)
    return ids


def outcome(show: dict, review: dict) -> dict:
    """The match outcome a review stands for, in the shape :func:`inf.fancaps.mal.matcher.match_show` returns."""
    if review['verdict'] == 'not_on_mal':
        episodes = {e['id']: dict(status='not_on_mal', pairs=None, evidence=None,
                                  note='reviewed by hand: MyAnimeList has no entry for this show')
                    for e in show['episodes']}
        return dict(status='not_on_mal', method='reviewed', episodes=episodes, mal_ids=[], candidate_mal_ids=[],
                    note=None, tools=0, reviewed_at=review['reviewed_at'])
    episodes = {}
    for ep_id, e in zip(review['episode_ids'], review['episodes']):
        episodes[ep_id] = dict(status='exact', pairs=[list(p) for p in e['pairs']], evidence='reviewed',
                               note=e.get('note'))
    return dict(status='exact', method='reviewed', episodes=episodes, mal_ids=mal_ids_of(review),
                candidate_mal_ids=[], note=None, tools=0, reviewed_at=review['reviewed_at'])
