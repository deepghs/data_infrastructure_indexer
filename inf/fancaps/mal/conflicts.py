"""No MyAnimeList episode may be claimed as exact by two different Fancaps shows, unless that is proven.

The judges can agree and still be wrong in the same way: 'Cat's Eye Season 2' mapped onto the first season's
episodes, a sequel mapped onto the wrong season. Such a mistake shows up as one MAL episode claimed by two Fancaps
shows. Two cases are fine and are kept:

* the same show uploaded twice to Fancaps: both claim exactly the same episodes and the titles carry the same
  sequel markers, or the titles are the same and every shared MAL episode is claimed under the same Fancaps label
  in both (one upload may hold an OVA more, or miss an episode);
* both shows were reviewed by hand (the reviewer saw the overlap).

Every other claim is taken back from the shows that were not reviewed: the episode becomes ``unresolved`` with a
note naming the other show, and the show is looked at again (by hand, see :mod:`.review`).
"""
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from .tables import Store, show_status
from .text import normalize, parse_label, season_markers

Pair = Tuple[int, object]


def _label_key(label: str) -> str:
    """'Episode 5' and 'Episode 5: Some Title' are the same label; anything else is compared as written."""
    parsed = parse_label(label)
    if parsed['kind'] in ('num', 'frac', 'merged'):
        return f'{parsed["kind"]}:{parsed["nums"]}'
    return normalize(label)


def _labels(store: Store, bid: int) -> Dict[Pair, Set[str]]:
    out: Dict[Pair, Set[str]] = defaultdict(set)
    for r in store.episodes.get(bid, []):
        if r['status'] == 'exact':
            for p in r['mal_pairs']:
                out[(p['anime_id'], p['episode_id'])].add(_label_key(r['fancaps_title']))
    return out


def _same_title(a: str, b: str) -> bool:
    return normalize((a or '').replace('×', 'x')) == normalize((b or '').replace('×', 'x'))


def _claims(store: Store) -> Dict[int, Set[Pair]]:
    out: Dict[int, Set[Pair]] = {}
    for bid, rows in store.episodes.items():
        out[bid] = {(p['anime_id'], p['episode_id']) for r in rows if r['status'] == 'exact' for p in r['mal_pairs']
                    if p['episode_id'] is not None}
    return out


def duplicates(a: dict, b: dict, claims_a: Set[Pair], claims_b: Set[Pair], labels_a: Dict[Pair, Set[str]] = None,
               labels_b: Dict[Pair, Set[str]] = None) -> bool:
    """Whether two shows are the same upload twice."""
    if claims_a == claims_b and season_markers(a['fancaps_title']) == season_markers(b['fancaps_title']):
        return True
    if labels_a is None or not _same_title(a['fancaps_title'], b['fancaps_title']):
        return False
    return all(labels_a[p] == labels_b[p] for p in claims_a & claims_b)


def find_conflicts(store: Store) -> Dict[int, Dict[Pair, List[int]]]:
    """``{bangumi id: {pair: [other bangumi ids]}}`` of the claims a show has to give back."""
    claims = _claims(store)
    labels = {bid: _labels(store, bid) for bid in claims}
    holders: Dict[Pair, List[int]] = defaultdict(list)
    for bid, pairs in claims.items():
        for pair in pairs:
            holders[pair].append(bid)
    lose: Dict[int, Dict[Pair, List[int]]] = defaultdict(dict)
    for pair, bids in holders.items():
        if len(bids) < 2:
            continue
        for bid in bids:
            row = store.bangumi[bid]
            if row.get('method') == 'reviewed':
                continue
            others = [o for o in bids
                      if o != bid and not duplicates(row, store.bangumi[o], claims[bid], claims[o], labels[bid],
                                                     labels[o])]
            if others:
                lose[bid][pair] = sorted(others)
    return dict(lose)


def resolve_conflicts(store: Store) -> Dict[int, int]:
    """Take back the conflicting claims in place; returns ``{bangumi id: episodes taken back}``."""
    taken: Dict[int, int] = {}
    for bid, pairs in find_conflicts(store).items():
        row = store.bangumi[bid]
        names = {o: store.bangumi[o]['fancaps_title'] for others in pairs.values() for o in others}
        count = 0
        rows = []
        for r in store.episodes[bid]:
            hit = [(p['anime_id'], p['episode_id']) for p in r['mal_pairs']
                   if (p['anime_id'], p['episode_id']) in pairs]
            if r['status'] == 'exact' and hit:
                other = pairs[hit[0]][0]
                r = dict(r, status='unresolved', mal_pairs=[], evidence=None,
                         note=f'MAL {hit[0][0]} episode {hit[0][1]} is also claimed by show {other} '
                              f'({names[other]})'[:200])
                count += 1
            rows.append(r)
        proven = []
        for r in rows:
            if r['status'] == 'exact':
                for p in r['mal_pairs']:
                    if p['anime_id'] not in proven:
                        proven.append(p['anime_id'])
        lost = [i for i in list(row['mal_ids']) + list(row['candidate_mal_ids']) if i not in proven]
        store.episodes[bid] = rows
        store.bangumi[bid] = dict(
            row, status=show_status(r['status'] for r in rows), mal_ids=[i for i in row['mal_ids'] if i in proven],
            candidate_mal_ids=list(dict.fromkeys(lost)),
            exact_episodes=sum(1 for r in rows if r['status'] == 'exact'),
            unresolved_episodes=sum(1 for r in rows if r['status'] == 'unresolved'),
            not_on_mal_episodes=sum(1 for r in rows if r['status'] == 'not_on_mal'))
        taken[bid] = count
    return taken
