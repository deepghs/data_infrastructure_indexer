"""Match one show end to end: show level, then episode level."""
from typing import Dict, List

from . import episodes as ep_level
from .llm import LlmClient, ToolBox
from .showlevel import (anilist_candidates, answer_ids, judge_show, mal_candidates, rule_decide, show_guard,
                        top_candidates)
from .sources import Sources
from .tables import show_status


class UpstreamUnavailable(RuntimeError):
    """MAL could not be read. The show is not recorded, so the next run tries it again."""


def _all(show: dict, status: str, note: str) -> Dict[int, dict]:
    return {ep['id']: dict(status=status, pairs=None, evidence=None, note=note) for ep in show['episodes']}


def _outcome(show: dict, how: str, episodes: Dict[int, dict], mal_ids: List[int], candidates: List[int],
             note: str = None, tools: int = 0) -> dict:
    return dict(status=show_status(e['status'] for e in episodes.values()), method=how, episodes=episodes,
                mal_ids=mal_ids, candidate_mal_ids=[c for c in candidates if c not in mal_ids], note=note, tools=tools)


def match_show(sources: Sources, client: LlmClient, show: dict) -> dict:
    """The outcome of one show: ``status``, ``method``, ``mal_ids``, ``candidate_mal_ids``, ``episodes``.

    ``method`` records how the entries were found (``rule`` or ``agent``) and how the episodes were mapped
    (``code`` or ``plan``), e.g. ``rule+code``.
    """
    toolbox = ToolBox(sources)
    cands = mal_candidates(sources, show)
    chosen = rule_decide(show, cands)
    if chosen is not None:
        ids, found_by, tools = [chosen], 'rule', 0
    else:
        al = anilist_candidates(sources, show)
        answers = [judge_show(client, toolbox, model, show, cands, al) for model in client.models]
        tools = sum(a['tools'] for a in answers)
        verdicts = [(a['answer'] or {}).get('verdict') for a in answers]
        if all(v == 'not_on_mal' for v in verdicts):
            return _outcome(show, 'agent', _all(show, 'not_on_mal', 'both judges found no MAL entry'), [], [],
                            tools=tools)
        ids = []
        for answer in answers:
            for mal_id in answer_ids(answer):
                if mal_id not in ids:
                    ids.append(mal_id)
        found_by = 'agent'
        if not ids:
            hints = top_candidates(show, cands)
            return _outcome(show, 'agent', _all(show, 'unresolved', 'the judges could not settle on an entry'), [],
                            hints, tools=tools)
    entries = {i: sources.mal_entry(i) for i in ids}
    unreadable = [i for i, e in entries.items() if 'error' in e]
    if unreadable:
        raise UpstreamUnavailable(f'MAL entries {unreadable} could not be read')
    problems = show_guard(sources, show, ids, cands)
    if problems:
        return _outcome(show, found_by, _all(show, 'unresolved', f'show level check: {problems[0]}'[:200]), [],
                        ids, tools=tools)
    mapped = ep_level.map_episodes(client, toolbox, show, ids)
    return _outcome(show, f'{found_by}+{mapped["method"]}', mapped['episodes'], mapped['mal_ids'],
                    mapped['candidate_mal_ids'], tools=tools + mapped['tools'])
