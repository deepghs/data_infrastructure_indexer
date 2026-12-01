"""Episode level: which MAL episode is each Fancaps episode?

A show that maps to a single MAL entry with plain ``Episode N`` labels is mapped by code. Everything else is
mapped by two judges that each write a *plan* (rules over fancaps positions); code expands every plan,
checks it, and an episode is ``exact`` only where both checked plans give the same pairs.

Evidence code can check without trusting any model:

* the label and the MAL episode title (where Fancaps names the episode);
* air order (a special that aired before or after the series must sit first or last);
* the screenshot count. Fancaps captures about one frame every two seconds (0.46 to 0.56 per second across
  shows, about 1% spread inside a show), so the count of an episode is its length: a 48 minute upload among
  24 minute ones is a special or a double episode, and it pins where the special sits.
"""
import json
import re
import statistics
from typing import Dict, List, Optional, Set

from .llm import LlmClient, ToolBox, first_json, run_tool_calls
from .sources import Sources
from .text import parse_label, similarity

#: Relative tolerance between a screenshot-derived length and a MAL length.
DUR_TOL = 0.25
SERIES_TYPES = {'TV', 'ONA'}
_DEFAULT_RATE = 0.5  # shots per second when a show gives too little to measure it

PLAN_SYSTEM = """You map EVERY episode of one fancaps.net anime show to MyAnimeList (MAL) episodes, exactly.

Target per fancaps episode (identified by its 1-based position "pos" in the fancaps list):
- a list of [mal_anime_id, mal_episode_number] pairs: normally one pair; two or more when one fancaps upload holds several MAL episodes (e.g. "Episode 1 & 2");
- [mal_anime_id, null] when the episode belongs to that MAL entry's show but MAL has no matching episode;
- "unresolved" when the evidence does not settle it. Never guess; unresolved is a correct answer when unsure.
If MAL has no entry for the show at all, answer {"not_on_mal": true, "why": "..."}.

Facts you must respect:
- MAL splits seasons, split cours, OVAs, specials, recaps and movies into separate entries; each entry numbers its own episodes from 1.
- fancaps sometimes numbers continuously across MAL entries (Gintama up to 367), sometimes continues from the previous season (season 2 numbered 13-24), sometimes from 1. Decide from the episode counts and relations.
- Labels like "OVA", "Special", "Episode 10.5" are usually separate MAL entries (OVA / Special / TV Special type) or recaps; check relations and search before deciding.
- A fancaps label "Episode N" is evidence that the upload IS episode N; do not shift numbering away from the
  labels unless a tool result or the length annotation proves an insertion/omission. Positions marked
  "[length ~X min]" differ in length from a regular episode: a much longer one is usually a special or a
  double episode, a much shorter one is usually a broken/partial upload of the labelled episode.
- After an inserted special, continue the series with "mal_ep_start": "next" instead of computing numbers.
- Broadcast order can differ from MAL entry order (e.g. a re-broadcast interleaving two seasons). Only map such cases if a tool result gives the actual order; otherwise mark those positions unresolved.
- Every mal_anime_id must come from tool results or the given entries, never from memory.

Use tools as needed (mal_search, mal_detail, mal_episodes, anilist_search, web_search, web_fetch), then answer with ONLY this JSON:
{"mal_ids": [entry ids actually used, air order],
 "rules": [
   {"pos": "a-b", "mal_id": ID, "mal_ep_start": K},        // pos a -> episode K, a+1 -> K+1, ...
   {"pos": "a-b", "mal_id": ID, "mal_ep_start": "next"},   // continue ID right after its previous rule (code counts)
   {"pos": "a", "pairs": [[ID, K], [ID, K+1]]},             // one fancaps upload = several MAL episodes
   {"pos": "a-b", "mal_id": ID, "mal_ep": null},             // belongs to ID but no MAL episode
   {"pos": "a-b", "unresolved": true, "why": "..."}
 ],
 "notes": "one or two sentences: numbering scheme and evidence"}
Every position 1..N must be covered by exactly one rule."""  # noqa: E501


# --- lengths -----------------------------------------------------------------------------------------
def shots(show: dict, pos: int) -> Optional[int]:
    return show['shots'][pos - 1]


def entry_count(entry: dict) -> Optional[int]:
    """Highest valid episode number: the MAL count, or for an entry without one the listed episodes."""
    if entry.get('episodes'):
        return entry['episodes']
    return max([x['n'] for x in entry.get('ep_list') or []], default=None)


def ep_duration(sources: Sources, mal_id: int, k: Optional[int]) -> Optional[int]:
    """Seconds of MAL episode ``k``: its own listed length, else the entry's 'per ep' length."""
    entry = sources.mal_entry(mal_id)
    if 'error' in entry or k is None:
        return None
    own = next((x.get('duration') for x in entry.get('ep_list') or [] if x['n'] == k), None)
    return own or entry.get('duration_sec')


def _pairs_duration(sources: Sources, pairs: List[list]) -> Optional[int]:
    durs = [ep_duration(sources, m, k) for m, k in pairs]
    return sum(durs) if durs and all(durs) else None


def show_rate(sources: Sources, show: dict, mapping: Dict[int, object]) -> float:
    """Shots per second of this show, the median over positions whose MAL length is known."""
    rates = []
    for pos, pairs in mapping.items():
        if not isinstance(pairs, list) or not shots(show, pos):
            continue
        dur = _pairs_duration(sources, pairs)
        if dur:
            rates.append(shots(show, pos) / dur)
    return statistics.median(rates) if len(rates) >= 3 else _DEFAULT_RATE


def _typical(show: dict) -> Optional[float]:
    counts = [c for c in show['shots'] if c]
    return statistics.median(counts) if counts else None


def duration_issues(sources: Sources, show: dict, mapping: Dict[int, object], issues: Dict[int, List[str]]):
    """Screenshot-count checks.

    A position whose label is the MAL episode number is compared with the show's own typical upload: shorter
    is a partial upload (the label still names the episode), longer must be backed by MAL listing a long
    episode too. This avoids trusting per-episode MAL lengths, which are sometimes wrong. Shifted positions
    are compared with the MAL lengths of what they were mapped to.
    """
    rate = show_rate(sources, show, mapping)
    typical = _typical(show)
    for pos, pairs in mapping.items():
        if not isinstance(pairs, list) or any(k is None for _, k in pairs) or not shots(show, pos):
            continue
        count = shots(show, pos)
        label = parse_label(show['episodes'][pos - 1]['title'])
        durs = [ep_duration(sources, m, k) for m, k in pairs]
        if label['kind'] == 'num' and len(pairs) == 1 and pairs[0][1] == label['nums'][0]:
            if typical and count > typical * (1 + DUR_TOL):
                mal_long = bool(durs[0] and durs[0] * rate > typical * (1 + DUR_TOL))
                if not mal_long:
                    issues.setdefault(pos, []).append(
                        f'upload ~{count / rate / 60:.0f} min is longer than a regular episode '
                        f'(~{typical / rate / 60:.0f} min) but MAL lists {pairs} as regular length')
            continue
        if all(durs) and abs(count / (rate * sum(durs)) - 1) > DUR_TOL:
            issues.setdefault(pos, []).append(
                f'duration mismatch: ~{count / rate / 60:.1f} min on Fancaps vs {sum(durs) / 60:.1f} min on MAL '
                f'for {pairs}')


def fingerprint_proves(sources: Sources, show: dict, mapping: Dict[int, object], o_pos: List[int], o: int,
                       series: List[int]) -> bool:
    """True when screenshot counts alone pin the positions of entry ``o`` among the series episodes: its
    length differs clearly (>= 40%) from a series episode, every position given to it matches that length,
    and no series-mapped position looks like it."""
    entry = sources.mal_entry(o)
    o_dur = entry.get('duration_sec') or ep_duration(sources, o, 1)
    s_durs = [x.get('duration') for i in series for x in sources.mal_entry(i).get('ep_list') or []
              if x.get('duration')]
    s_dur = statistics.median(s_durs) if s_durs else max(
        (sources.mal_entry(i).get('duration_sec') or 0) for i in series)
    if not o_dur or not s_dur or abs(o_dur / s_dur - 1) < 0.4:
        return False
    rate = show_rate(sources, show, mapping)
    for pos in o_pos:
        dur = _pairs_duration(sources, mapping[pos])
        if not shots(show, pos) or not dur or abs(shots(show, pos) / (rate * dur) - 1) > DUR_TOL:
            return False
    for pos, pairs in mapping.items():
        if pos in o_pos or not isinstance(pairs, list) or pairs[0][0] not in series:
            continue
        if shots(show, pos) and abs(shots(show, pos) / (rate * o_dur) - 1) <= DUR_TOL:
            return False
    return True


def placement_issues(sources: Sources, show: dict, mapping: Dict[int, object], issues: Dict[int, List[str]]):
    """Plain ``Episode N`` labels carry no hint where a special, OVA or movie sits among series episodes.

    Air order is the evidence code can check: an entry aired before the series must come first, one aired
    after it last. One aired during the run has no provable position from numbers alone, so every
    plain-numbered position is unresolvable (any of them may be shifted), unless the screenshot counts pin it.
    """
    plain = {}
    for pos, pairs in mapping.items():
        label = parse_label(show['episodes'][pos - 1]['title'])
        if isinstance(pairs, list) and label['kind'] == 'num' and not label['text']:
            plain[pos] = pairs
    ids = {mid for pairs in plain.values() for mid, _ in pairs}
    series = [i for i in ids if sources.mal_entry(i).get('type') in SERIES_TYPES]
    others = [i for i in ids if i not in series]
    if not series or not others:
        return
    first_aired = min(sources.mal_entry(i).get('aired_from') or '9999' for i in series)
    last_aired = max(sources.mal_entry(i).get('aired_to') or sources.mal_entry(i).get('aired_from') or ''
                     for i in series)
    series_pos = [pos for pos, pairs in plain.items() if pairs[0][0] in series]
    for o in others:
        aired = sources.mal_entry(o).get('aired_from') or ''
        o_pos = [pos for pos, pairs in plain.items() if pairs[0][0] == o]
        if aired and aired < first_aired:
            bad = [pos for pos in o_pos if pos > min(series_pos)]
            why = f'{o} aired before the series but is placed after series episodes'
        elif aired and last_aired and aired > last_aired:
            bad = [pos for pos in o_pos if pos < max(series_pos)]
            why = f'{o} aired after the series but is placed before series episodes'
        elif fingerprint_proves(sources, show, mapping, o_pos, o, series):
            continue
        else:
            bad = list(plain)
            why = (f'{o} ({sources.mal_entry(o).get("type")}, aired {aired}) aired during the series run; its '
                   f'position among plain-numbered episodes cannot be proven')
        for pos in bad:
            issues.setdefault(pos, []).append(why)


# --- plans -------------------------------------------------------------------------------------------
def _parse_pos(text, n: int):
    text = str(text).strip()
    m = re.match(r'^(\d+)\s*-\s*(\d+)$', text)
    a, b = (int(m.group(1)), int(m.group(2))) if m else (int(text), int(text))
    if not 1 <= a <= b <= n:
        raise ValueError(f'pos {text} outside 1..{n}')
    return a, b


def expand(n: int, plan: dict, base: Optional[Dict[int, object]] = None) -> Dict[int, object]:
    """A plan as ``{position: pairs | 'unresolved' | 'not_on_mal'}``.

    Raises ``ValueError`` on malformed, overlapping or incomplete rules. With ``base`` the plan is a patch:
    its rules override those positions and everything else keeps the base value, because a model asked to
    correct a plan often returns only the rules it changes.
    """
    if plan.get('not_on_mal'):
        return {pos: 'not_on_mal' for pos in range(1, n + 1)}
    out: Dict[int, object] = {}
    last_ep: Dict[int, int] = {}  # per entry the highest episode assigned so far, for "mal_ep_start": "next"
    for rule in sorted(plan.get('rules') or [], key=lambda r: _parse_pos(r['pos'], n)[0]):
        a, b = _parse_pos(rule['pos'], n)
        if 'mal_id' in rule and 'mal_ep_start' not in rule and isinstance(rule.get('mal_ep'), int):
            rule = dict(rule, mal_ep_start=rule['mal_ep'])
        if str(rule.get('mal_ep_start')).lower() == 'next':
            rule = dict(rule, mal_ep_start=last_ep.get(int(rule['mal_id']), 0) + 1)
        if 'mal_id' in rule and rule.get('mal_ep_start') is not None:
            last_ep[int(rule['mal_id'])] = int(rule['mal_ep_start']) + (b - a)
        for pos in range(a, b + 1):
            if pos in out:
                raise ValueError(f'pos {pos} covered twice')
            if rule.get('unresolved'):
                out[pos] = 'unresolved'
            elif 'pairs' in rule:
                if a != b:
                    raise ValueError('pairs rule must cover one position')
                out[pos] = [[int(x), None if y is None else int(y)] for x, y in rule['pairs']]
            elif rule.get('mal_ep', 'x') is None:
                out[pos] = [[int(rule['mal_id']), None]]
            else:
                out[pos] = [[int(rule['mal_id']), int(rule['mal_ep_start']) + (pos - a)]]
    if base:
        out = {**base, **out}
    missing = [pos for pos in range(1, n + 1) if pos not in out]
    if missing:
        raise ValueError(f'{len(missing)} positions uncovered, first {missing[:5]}')
    return out


def verify_mapping(sources: Sources, show: dict, mapping: Dict[int, object], seen: Set[int]) -> Dict[int, List[str]]:
    """Per-position findings; a finding keeps that position from being ``exact``."""
    issues: Dict[int, List[str]] = {}
    episodes = show['episodes']
    used: Dict[tuple, List[int]] = {}
    # ids one hop away from an entry the model saw are known to exist and to belong to the franchise
    seen = set(seen)
    for i in list(seen):
        for group in sources.mal_entry(i).get('relations') or []:
            seen.update(x['mal_id'] for x in group['entries'])
    for pos, pairs in mapping.items():
        if not isinstance(pairs, list):
            continue
        label = parse_label(episodes[pos - 1]['title'])
        for mid, k in pairs:
            found = []
            if mid not in seen:
                found.append(f'id {mid} was not in any tool result')
            entry = sources.mal_entry(mid)
            if 'error' in entry:
                found.append(f'id {mid} lookup failed')
            else:
                count = entry_count(entry)
                airing = (entry.get('status') or '').startswith('Currently')
                if k is not None and count and k > count and not airing:
                    found.append(f'episode {k} is beyond the {count} of {mid}')
                if k is not None and k < 1:
                    found.append(f'episode {k} is below 1')
                if label['kind'] in ('special', 'frac') and k is not None and entry.get('type') == 'TV':
                    recaps = {x['n'] for x in entry.get('ep_list') or [] if x['recap']}
                    if k not in recaps:
                        found.append(f'label "{episodes[pos - 1]["title"][:30]}" mapped to a regular TV episode')
                if label['text'] and k is not None:
                    mal_title = next((x['title'] for x in entry.get('ep_list') or [] if x['n'] == k), None)
                    if mal_title and similarity(label['text'], mal_title) < 0.5:
                        found.append(f'title mismatch "{label["text"][:30]}" vs "{mal_title[:30]}"')
            if k is not None:
                used.setdefault((mid, k), []).append(pos)
            if found:
                issues.setdefault(pos, []).extend(found)
    for (mid, k), positions in used.items():
        # identical labels are Fancaps duplicate uploads, not a collision
        if len(positions) > 1 and len({episodes[p - 1]['title'] for p in positions}) > 1:
            for pos in positions:
                issues.setdefault(pos, []).append(f'({mid},{k}) is also used by positions {positions}')
    duration_issues(sources, show, mapping, issues)
    placement_issues(sources, show, mapping, issues)
    return issues


# --- compact views for the prompt --------------------------------------------------------------------
def fancaps_view(show: dict) -> List[str]:
    """Positions with labels; runs of plain consecutive ``Episode N`` collapse into one line.

    Positions whose length is far from the show's typical one get their estimate appended, so a double
    length special or a broken upload is visible to the model."""
    typical = _typical(show)
    rows, run = [], None
    for pos, ep in enumerate(show['episodes'], 1):
        label = parse_label(ep['title'])
        count = shots(show, pos)
        odd = bool(typical and count and abs(count / typical - 1) > 0.3)
        plain = label['kind'] == 'num' and not label['text'] and not odd
        title = ep['title']
        if odd:
            title = (f'{title} [length ~{count / _DEFAULT_RATE / 60:.0f} min, '
                     f'typical ~{typical / _DEFAULT_RATE / 60:.0f} min]')
        if plain and run and label['nums'][0] == run[3] + 1 and pos == run[1] + 1:
            run[1], run[3] = pos, label['nums'][0]
            continue
        if run:
            rows.append(run)
            run = None
        if plain:
            run = [pos, pos, label['nums'][0], label['nums'][0]]
        else:
            rows.append((pos, title))
    if run:
        rows.append(run)
    lines = []
    for row in rows:
        if isinstance(row, list):
            lines.append(f'pos {row[0]}-{row[1]}: Episode {row[2]}..{row[3]}' if row[0] != row[1]
                         else f'pos {row[0]}: Episode {row[2]}')
        else:
            lines.append(f'pos {row[0]}: {row[1]}')
    return lines


def entry_view(sources: Sources, mal_id: int) -> dict:
    entry = sources.mal_entry(mal_id)
    if 'error' in entry:
        return dict(mal_id=mal_id, error=entry['error'])
    listed = entry.get('ep_list') or []
    sample = listed[:3] + listed[-3:] if len(listed) > 6 else listed
    return dict(mal_id=mal_id, title=entry['title'], english=entry.get('english'), type=entry['type'],
                episodes=entry['episodes'], status=entry['status'],
                aired=f"{entry['aired_from']}..{entry['aired_to']}", listed_episodes=len(listed),
                recap_episodes=[x['n'] for x in listed if x['recap']][:10],
                episode_samples=[f"{x['n']}: {x['title']}" for x in sample], relations=entry.get('relations'))


# --- one judge ---------------------------------------------------------------------------------------
def plan_with(client: LlmClient, toolbox: ToolBox, model: str, show: dict, cand_ids: List[int],
              feedback: Optional[str] = None, prev: Optional[dict] = None,
              base: Optional[Dict[int, object]] = None) -> dict:
    """One model writes (or corrects) a plan. Returns ``plan``, ``mapping`` (None when unusable), ``seen``,
    ``tools``, ``repairs`` and ``error``."""
    sources, n = toolbox.sources, len(show['episodes'])
    seen: Set[int] = set(cand_ids)
    user = json.dumps(dict(fancaps_title=show['title'], fancaps_episode_count=n, fancaps_episodes=fancaps_view(show),
                           candidate_entries=[entry_view(sources, i) for i in cand_ids]), ensure_ascii=False)
    messages = [{'role': 'system', 'content': PLAN_SYSTEM}, {'role': 'user', 'content': user}]
    if feedback:
        messages += [{'role': 'assistant', 'content': json.dumps(prev, ensure_ascii=False)},
                     {'role': 'user', 'content': feedback}]
    tools_used, repairs, budget_told, plan = 0, 0, False, None
    for _ in range(16):
        offer = tools_used < 10
        if not offer and not budget_told:
            budget_told = True
            messages.append({'role': 'user', 'content': 'Tool budget used up. Reply now with ONLY the final JSON '
                             'plan; mark positions you could not settle as unresolved.'})
        reply = client.chat(model, messages, toolbox.specs() if offer else None, max_tokens=6000)
        message = reply['choices'][0]['message']
        calls = (message.get('tool_calls') or []) if offer else []
        if calls:
            messages.append({'role': 'assistant', 'content': message.get('content') or '', 'tool_calls': calls})
            messages.extend(run_tool_calls(toolbox, calls, seen))
            tools_used += len(calls)
            continue
        plan = first_json(message.get('content') or '')
        try:
            if not isinstance(plan, dict):
                raise ValueError('no JSON object')
            return dict(plan=plan, mapping=expand(n, plan, base), seen=seen, tools=tools_used, repairs=repairs,
                        error=None)
        except (ValueError, KeyError, TypeError) as err:
            repairs += 1
            if repairs > 2:
                return dict(plan=plan, mapping=None, seen=seen, tools=tools_used, repairs=repairs,
                            error=f'bad plan: {err}')
            messages += [{'role': 'assistant', 'content': message.get('content') or ''},
                         {'role': 'user',
                          'content': f'The plan is invalid: {err}. Reply with ONLY the corrected JSON.'}]
    return dict(plan=None, mapping=None, seen=seen, tools=tools_used, repairs=repairs, error='no final plan')


# --- one show ----------------------------------------------------------------------------------------
def simple_mapping(sources: Sources, show: dict, mal_ids: List[int]) -> Optional[Dict[int, List[list]]]:
    """Pure code: one entry, every label a plain ``Episode N`` inside the entry's range, no length outlier.
    None when anything is out of the ordinary."""
    if len(mal_ids) != 1:
        return None
    entry = sources.mal_entry(mal_ids[0])
    if 'error' in entry:
        return None
    limit = entry_count(entry)
    mapping: Dict[int, List[list]] = {}
    for pos, ep in enumerate(show['episodes'], 1):
        label = parse_label(ep['title'])
        if label['kind'] != 'num' or not limit or not 1 <= label['nums'][0] <= limit:
            return None
        mapping[pos] = [[mal_ids[0], label['nums'][0]]]
    issues: Dict[int, List[str]] = {}
    duration_issues(sources, show, mapping, issues)
    return None if issues else mapping


def classify_evidence(sources: Sources, show: dict, pos: int, pairs: List[list], rate: float) -> str:
    """Why an exact answer can be believed: ``title`` (the episode name matches MAL's), ``label`` (the label
    number is the MAL episode), ``duration`` (the screenshot count matches the MAL length) or ``consensus``
    (two judges agree and the checks pass, nothing objective beyond that)."""
    label = parse_label(show['episodes'][pos - 1]['title'])
    mid, k = pairs[0]
    if label['text'] and k is not None:
        entry = sources.mal_entry(mid)
        mal_title = next((x['title'] for x in entry.get('ep_list') or [] if x['n'] == k), None)
        if mal_title and similarity(label['text'], mal_title) >= 0.5:
            return 'title'
    if label['kind'] == 'num' and len(pairs) == 1 and k == label['nums'][0]:
        return 'label'
    dur = _pairs_duration(sources, pairs)
    if dur and shots(show, pos) and abs(shots(show, pos) / (rate * dur) - 1) <= DUR_TOL:
        return 'duration'
    return 'consensus'


def _reason(a, b, issues_a, issues_b) -> str:
    if a is None or b is None:
        return 'a judge could not produce a usable plan'
    found = (issues_a or []) + (issues_b or [])
    if found:
        return found[0][:200]
    if a == 'unresolved' or b == 'unresolved':
        return 'a judge found the evidence insufficient'
    return 'the two judges gave different answers'


def map_episodes(client: LlmClient, toolbox: ToolBox, show: dict, cand_ids: List[int]) -> dict:
    """Map every episode of one show.

    Returns ``method`` ('code' or 'plan'), ``episodes`` ({fancaps episode id: {status, pairs, evidence,
    note}}), ``mal_ids`` (entries proven by exact episodes, air order) and ``candidate_mal_ids`` (entries
    the judges considered but nothing proved).
    """
    sources = toolbox.sources
    episodes = show['episodes']
    simple = simple_mapping(sources, show, cand_ids)
    if simple is not None:
        rate = show_rate(sources, show, simple)
        return dict(method='code', mal_ids=list(cand_ids), candidate_mal_ids=[], tools=0, repairs=0,
                    episodes={ep['id']: dict(status='exact', pairs=simple[pos], note=None,
                                             evidence=classify_evidence(sources, show, pos, simple[pos], rate))
                              for pos, ep in enumerate(episodes, 1)})
    runs = {}
    for model in client.models:
        run = plan_with(client, toolbox, model, show, cand_ids)
        if not run['mapping']:  # one fresh try before a failed judge pulls the whole show to unresolved
            run = plan_with(client, toolbox, model, show, cand_ids)
        runs[model] = run
    # Self-correction only: a judge sees what the checks found in ITS OWN plan, never the other judge's answer.
    # Showing the other answer made cautious judges flip to agree, which turned one unproven guess into a fake
    # two-judge consensus.
    for model in client.models:
        run = runs[model]
        if not run['mapping']:
            continue
        own = verify_mapping(sources, show, run['mapping'], run['seen'])
        if not own:
            continue
        lines = [f'pos {pos} ({episodes[pos - 1]["title"][:40]}): {run["mapping"].get(pos)} -> {found}'
                 for pos, found in sorted(own.items())]
        feedback = ('Automatic checks found problems in your plan:\n' + '\n'.join(lines[:60]) + '\nRe-check with '
                    'tools. Fix what the evidence supports; mark positions unresolved where it is not proven. '
                    'Reply with the JSON plan; you may return only the rules for positions you change, the rest '
                    'stays as before.')
        fixed = plan_with(client, toolbox, model, show, cand_ids, feedback, run['plan'], base=run['mapping'])
        if fixed['mapping']:
            runs[model] = dict(fixed, tools=run['tools'] + fixed['tools'], repairs=run['repairs'] + fixed['repairs'])
    first, second = (runs[m] for m in client.models)
    issues_a = verify_mapping(sources, show, first['mapping'], first['seen']) if first['mapping'] else {}
    issues_b = verify_mapping(sources, show, second['mapping'], second['seen']) if second['mapping'] else {}
    result: Dict[int, dict] = {}
    agreed: Dict[int, List[list]] = {}
    for pos, ep in enumerate(episodes, 1):
        a = (first['mapping'] or {}).get(pos)
        b = (second['mapping'] or {}).get(pos)
        if a == b == 'not_on_mal':
            result[ep['id']] = dict(status='not_on_mal', pairs=None, evidence=None, note=None)
        elif a == b and isinstance(a, list) and pos not in issues_a and pos not in issues_b:
            agreed[pos] = a
        else:
            result[ep['id']] = dict(status='unresolved', pairs=None, evidence=None,
                                    note=_reason(a, b, issues_a.get(pos), issues_b.get(pos)))
    rate = show_rate(sources, show, agreed)
    for pos, pairs in agreed.items():
        result[episodes[pos - 1]['id']] = dict(status='exact', pairs=pairs, note=None,
                                               evidence=classify_evidence(sources, show, pos, pairs, rate))
    proven: List[int] = []
    for v in result.values():
        for mid, _ in v['pairs'] or []:
            if mid not in proven:
                proven.append(mid)
    hinted: List[int] = []
    for run in (first, second):
        for pairs in (run['mapping'] or {}).values():
            for mid, _ in pairs if isinstance(pairs, list) else []:
                if mid not in proven and mid not in hinted:
                    hinted.append(mid)

    def air_order(mal_id):
        return sources.mal_entry(mal_id).get('aired_from') or '9999', mal_id

    return dict(method='plan', episodes=result, mal_ids=sorted(proven, key=air_order),
                candidate_mal_ids=sorted(hinted, key=air_order), tools=first['tools'] + second['tools'],
                repairs=first['repairs'] + second['repairs'])
