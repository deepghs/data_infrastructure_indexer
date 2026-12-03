"""Show level: which MAL entries does a Fancaps show correspond to?

Three layers, cheapest first:

1. a deterministic rule decides the easy majority (one MAL entry carries the title nearly verbatim and
   its episode count and year fit);
2. for the rest, two independently prompted judges search and answer;
3. whatever either of them picked goes through :func:`show_guard`, which catches what a language model
   misses easily, such as a sequel whose title only differs by one letter.
"""
import json
from typing import List, Optional, Set

from .llm import LlmClient, ToolBox, first_json, run_tool_calls
from .sources import Sources
from .text import all_titles, base_title, exact_title, normalize, parse_label, similarity, strip_year, title_year

SYSTEM = """You map one show from fancaps.net's ANIME section to its MyAnimeList (MAL) entry or entries.

Input: the fancaps show title (English, sometimes with a year), its episode count on fancaps, and a few episode titles, plus candidate lists that code already fetched from a MAL mirror and from AniList.

Rules:
- Every mal_id you output MUST have appeared in a tool result or in the given candidates. Never output an id from memory.
- MAL splits seasons, split-cours, OVAs and remakes into separate entries. Pick the entry for THIS season / version: "Season 2", "II", "2nd Season", "Part 2" and year tags like "(2011)" matter. Use mal_detail (relations, episode count, air dates) to tell sequels, remakes and split cours apart.
- Episode count: fancaps may hold fewer episodes than MAL (partial upload, still airing). If fancaps holds clearly MORE episodes than one MAL entry, it probably spans several entries (e.g. two cours, a special or OVA packed into the list, or a long series that MAL splits); then return all of them in order with verdict "multi".
- Non-Japanese animation (Chinese donghua, Korean, Western) is fine if MAL has an entry for it; still map it.
- If the show really has no MAL entry, answer "not_on_mal". If you cannot decide after checking, answer "unsure" and say why. Do not guess.
- Be economical: usually 1-4 tool calls are enough. Use web_search only when the MAL mirror and AniList do not settle it (unusual English title, ambiguous version).

Final answer: ONLY a JSON object, no prose around it:
{"verdict": "match" | "multi" | "not_on_mal" | "unsure",
 "mal_ids": [ints, in story order; one id for "match"],
 "confidence": "high" | "medium" | "low",
 "reason": "one or two sentences with the deciding facts (season, year, episode count)"}"""  # noqa: E501

_VERDICTS = ('match', 'multi', 'not_on_mal', 'unsure')


def schema_ok(answer) -> bool:
    return isinstance(answer, dict) and answer.get('verdict') in _VERDICTS and isinstance(answer.get('mal_ids'), list)


# --- candidates and the deterministic rule -----------------------------------------------------------
def mal_candidates(sources: Sources, show: dict) -> List[dict]:
    """MAL search hits for the title, and for the title without season marker or year."""
    found = sources.mal_search(show['title'])
    base = base_title(show['title'])
    if base != show['title']:
        known = {c['mal_id'] for c in found}
        found = found + [c for c in sources.mal_search(base) if c['mal_id'] not in known]
    return found[:10]


def anilist_candidates(sources: Sources, show: dict) -> List[dict]:
    """AniList is a cross-check only; when it is unavailable the judges work from MAL alone."""
    try:
        return sources.anilist_search(show['title'])[:5]
    except RuntimeError:
        return []


def _airing(entry: dict) -> bool:
    return (entry.get('status') or '').startswith('Currently')


def rule_decide(show: dict, cands: List[dict]) -> Optional[int]:
    """The one candidate the show is beyond doubt; None whenever anything leaves room for doubt.

    A show skips the judges only when every one of these holds:

    * exactly one candidate carries the Fancaps title (with or without its year tag) as its primary or English
      title, equal after dropping case, punctuation and decoration (so 'Record of Ragnarok II' never matches
      '... III', and a remake that shares the title leaves two candidates, hence doubt);
    * a year tag in the Fancaps title, if any, fits the year the entry first aired;
    * the episode count fits exactly: a finished entry has as many episodes as Fancaps lists, or Fancaps lists
      fewer, all labelled 'Episode k' with distinct k within the entry; an airing entry is not exceeded;
    * no other candidate carries the exact Fancaps title.
    """
    n = len(show['episodes'])
    year = title_year(show['title'])
    wanted = {normalize(show['title']), normalize(strip_year(show['title']))} - {''}
    hits = [c for c in cands if wanted & ({normalize(c.get('title')), normalize(c.get('english'))} - {''})]
    if len({c['mal_id'] for c in hits}) != 1:
        return None
    c = hits[0]
    if year and not (c.get('aired_from') and abs(int(c['aired_from'][:4]) - year) <= 1):
        return None
    eps, airing = c.get('episodes'), _airing(c)
    if airing:
        if eps and n > eps:
            return None
    else:
        if not eps or n > eps:
            return None
        if n < eps:
            labels = [parse_label(e['title']) for e in show['episodes']]
            nums = [lab['nums'][0] for lab in labels if lab['kind'] == 'num']
            if len(nums) != n or len(set(nums)) != n or not all(1 <= k <= eps for k in nums):
                return None
    return None if better_candidate(show, [c['mal_id']], cands) is not None else c['mal_id']


def better_candidate(show: dict, ids: List[int], cands: List[dict]) -> Optional[int]:
    """A candidate whose title equals the Fancaps title and whose episode count fits, that the choice skipped.

    Catches sequel slips such as 'Senki Zesshou Symphogear' answered with 'Senki Zesshou Symphogear G',
    which a similarity threshold lets through (0.96).
    """
    n = len(show['episodes'])
    by_id = {c.get('mal_id'): c for c in cands}
    # a chosen entry that itself carries the exact title is never beaten by another one (a real tie)
    if any(exact_title(show['title'], by_id[i]) for i in ids if i in by_id):
        return None
    for c in cands:
        if c.get('mal_id') in ids or not exact_title(show['title'], c):
            continue
        eps = c.get('episodes')
        if eps is None or n <= eps:
            return c['mal_id']
    return None


def show_guard(sources: Sources, show: dict, ids: List[int], cands: List[dict]) -> List[str]:
    """Show-level problems with the chosen entries: title far from every chosen entry, an exact-title
    candidate skipped, a year tag that matches none of them."""
    issues = []
    entries = [sources.mal_entry(i) for i in ids]
    if any('error' in e for e in entries):
        return ['an entry could not be read']
    titles = [t for e in entries for t in all_titles(e)]
    best = max((max(similarity(show['title'], t), similarity(base_title(show['title']), t)) for t in titles),
               default=0.0)
    if best < 0.45:
        issues.append(f'low title similarity {best:.2f}')
    alt = better_candidate(show, ids, cands)
    if alt is not None:
        issues.append(f'candidate {alt} carries the exact Fancaps title but was not chosen')
    year = title_year(show['title'])
    years = [int(e['aired_from'][:4]) for e in entries if e.get('aired_from')]
    if year and years and min(abs(y - year) for y in years) > 1:
        issues.append(f'year tag {year} fits none of the chosen entries ({years})')
    return issues


# --- the judge ---------------------------------------------------------------------------------------
def _answer_issues(sources: Sources, show: dict, ans: dict, seen: Set[int]) -> List[str]:
    """Findings a correction round can act on (episode count, year, ids not shown to the model)."""
    if ans.get('verdict') not in ('match', 'multi'):
        return []
    ids = [int(x) for x in ans.get('mal_ids') or []]
    issues = []
    unseen = [i for i in ids if i not in seen]
    if unseen:
        issues.append(f'ids never seen in tool output: {unseen}')
    entries = [sources.mal_entry(i) for i in ids]
    if any('error' in e for e in entries):
        return issues + ['mal detail lookup failed']
    n = len(show['episodes'])
    known = [e['episodes'] for e in entries if e.get('episodes')]
    airing = any(_airing(e) for e in entries)
    # strict on purpose: with small counts the one 'extra' Fancaps episode is exactly the separate OVA/movie
    # entry a single-id answer misses
    if known and len(known) == len(entries) and not airing and n > sum(known):
        issues.append(f'fancaps has {n} eps but MAL ids sum to {sum(known)}')
    year = title_year(show['title'])
    years = [int(e['aired_from'][:4]) for e in entries if e.get('aired_from')]
    if year and years and min(abs(y - year) for y in years) > 1:
        issues.append(f'year {year} vs MAL {years}')
    return issues


def judge_show(client: LlmClient, toolbox: ToolBox, model: str, show: dict, mal: List[dict], al: List[dict],
               max_tools: int = 8) -> dict:
    """Let one model decide which MAL entries a show corresponds to, using tools, with one correction round
    when the code finds a fixable discrepancy.

    Returns ``{'answer': dict or None, 'seen': ids the model was shown, 'tools': int, 'repairs': int}``.
    """
    sources = toolbox.sources
    seen: Set[int] = {c['mal_id'] for c in mal} | {c['idMal'] for c in al if c.get('idMal')}
    episodes = show['episodes']
    sample = [e['title'] for e in episodes[:3]]
    if len(episodes) > 5:
        sample += ['...'] + [e['title'] for e in episodes[-2:]]
    user = json.dumps(dict(fancaps_title=show['title'], fancaps_episode_count=len(episodes),
                           fancaps_episode_titles=sample, mal_mirror_candidates=mal, anilist_candidates=al),
                      ensure_ascii=False)
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
    tools_used, repairs, corrected, budget_told, final = 0, 0, False, False, None
    for _ in range(max_tools + 8):
        offer = tools_used < max_tools
        if not offer and not budget_told:
            budget_told = True
            messages.append({'role': 'user', 'content': 'Tool budget used up. Give the final JSON answer now.'})
        reply = client.chat(model, messages, toolbox.specs() if offer else None, max_tokens=4000)
        message = reply['choices'][0]['message']
        # some routes keep emitting tool calls after the tools were withdrawn; those are never executed
        calls = (message.get('tool_calls') or []) if offer else []
        if calls:
            messages.append({'role': 'assistant', 'content': message.get('content') or '', 'tool_calls': calls})
            messages.extend(run_tool_calls(toolbox, calls, seen))
            tools_used += len(calls)
            continue
        final = first_json(message.get('content') or '')
        if schema_ok(final) and not corrected:
            fixable = [i for i in _answer_issues(sources, show, final, seen)
                       if i.startswith(('fancaps has', 'year', 'ids never seen'))]
            if fixable:
                corrected = True
                messages.append({'role': 'assistant', 'content': message.get('content') or ''})
                messages.append({'role': 'user', 'content':
                                 'Automatic check failed: ' + '; '.join(fixable) + '. MAL episode counts of your ids '
                                 'must add up to cover the fancaps episode count. Check mal_detail relations '
                                 '(sequels, side stories, OVAs, split cours, remakes) for missing or wrong entries, '
                                 'then give the final JSON again. If the evidence really supports your answer, '
                                 'keep it and say why.'})
                continue
        if not schema_ok(final):
            repairs += 1
            if repairs > 2:
                final = None
                break
            messages.append({'role': 'assistant', 'content': message.get('content') or ''})
            messages.append({'role': 'user', 'content': 'That reply does not follow the required format. Reply '
                             'with ONLY the JSON object with keys verdict, mal_ids, confidence, reason.'})
            continue
        break
    return dict(answer=final if schema_ok(final) else None, seen=seen, tools=tools_used, repairs=repairs)


def answer_ids(answer: dict) -> List[int]:
    ans = answer.get('answer')
    if not ans or ans.get('verdict') not in ('match', 'multi'):
        return []
    out = []
    for x in ans.get('mal_ids') or []:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            pass
    return out


def top_candidates(show: dict, cands: List[dict], limit: int = 3) -> List[int]:
    """The search hits closest to the title, kept as hints for a show nobody could settle."""
    scored = sorted(((max((similarity(show['title'], t) for t in all_titles(c)), default=0.0), c['mal_id'])
                     for c in cands), reverse=True)
    return [mal_id for score, mal_id in scored[:limit] if score >= 0.6]
