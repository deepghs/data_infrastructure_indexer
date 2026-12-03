"""Movie level: does a Fancaps movie have a MyAnimeList entry, and which?

The movies section of Fancaps is mostly live action, so this is the gate in front of the image index: a
movie is taken in only when MAL has an entry for it, whatever the country or the style of the animation.
Three layers, cheapest first, the same shape as the anime show matching in :mod:`inf.fancaps.mal.showlevel`:

1. a MAL title search; a movie whose title is not even close to any hit is skipped without asking a model;
2. a deterministic rule takes in the movie whose title (with its year) is carried nearly verbatim by exactly
   one entry and whose length is plausible;
3. everything else goes to two independently prompted judges; the movie is taken in only when both name the
   same entries, skipped only when both find none, and left ``pending`` otherwise.

The screenshot count is turned into a rough running time (:data:`inf.fancaps.movies.site.SHOTS_PER_SECOND`)
and compared with the MAL length. Fancaps galleries are often partial or padded, so this only decides whether
the rule may be trusted and what the judges are told; it never rejects a match by itself.
"""
import json
import re
from typing import Callable, List, Optional, Set

from inf.fancaps.mal.llm import LlmClient, ToolBox, first_json, run_tool_calls
from inf.fancaps.mal.matcher import UpstreamUnavailable
from inf.fancaps.mal.showlevel import answer_ids, schema_ok
from inf.fancaps.mal.sources import Sources
from inf.fancaps.mal.text import all_titles, base_title, normalize, similarity
from .site import SHOTS_PER_SECOND

#: Titles at least this close to some search hit are worth a closer look; the rest are skipped unasked. A hit
#: between the weak and the strong bound counts only when its year fits the one in the title, or when the title
#: has no year to check (the older titles). Measured on the newest eighty movies, every movie MAL knows had a hit
#: at 0.81 or closer while the unrelated hits the search always returns sit between 0.6 and 0.8, nearly all with
#: the wrong year; measured on the 632 movies of the earlier catalog, 628 have such a hit (the other four are
#: known by their English title only, which the model finds with its own searches).
RELEVANT_SIMILARITY = 0.75
WEAK_SIMILARITY = 0.6
#: A hit this close to the title carries it "nearly verbatim".
RULE_SIMILARITY = 0.97
#: The rule is trusted only when the gallery is this close to the MAL length (the length must be known).
RULE_RATIO = (0.7, 1.3)

SYSTEM = """You decide whether a movie from fancaps.net's MOVIES section has a MyAnimeList (MAL) entry, and which one.

Input: the fancaps title (English, often with a year in parentheses; older titles have none), the number of screenshots fancaps holds and the rough running time that implies, plus candidate lists that code already fetched from a MAL mirror and from AniList.

Rules:
- The section is mostly live action. A live-action film that merely shares its title with an unrelated anime is "not_on_mal". Use the year, the format, the country, the studio and the running time to tell them apart.
- Any animation counts if MAL has an entry for it, whatever the country or style: Japanese anime, Chinese donghua, Korean or Western animation, cartoons. MAL types Movie, OVA, ONA, Special and TV Special all count. A MAL entry of type TV counts only when the fancaps film is that very production.
- The running time is a hint only: fancaps galleries are often partial (far too short) or padded (too long). A clearly wrong running time with an otherwise exact title and year is still the same film.
- Remakes, sequels and parts have their own entries ("Part 2", "2", a different year). Pick the entry for THIS film. A film that MAL splits into several entries (a compilation, a short film collection) returns all of them in order with verdict "multi".
- Every mal_id you output MUST have appeared in a tool result or in the given candidates. Never output an id from memory.
- If MAL really has no entry for it, answer "not_on_mal". If you cannot decide after checking, answer "unsure" and say why. Do not guess.
- Be economical: usually 1-3 tool calls are enough. Use web_search only when the MAL mirror and AniList do not settle it.

Final answer: ONLY a JSON object, no prose around it:
{"verdict": "match" | "multi" | "not_on_mal" | "unsure",
 "mal_ids": [ints; one id for "match"],
 "confidence": "high" | "medium" | "low",
 "reason": "one or two sentences with the deciding facts (year, format, country, running time)"}"""  # noqa: E501

_YEAR = re.compile(r'\s*\(((?:19|20)\d\d)\)?\s*$')


def movie_year(title: str) -> Optional[int]:
    """The year in a title such as ``Ne Zha (2019)`` (a few titles lost the closing parenthesis)."""
    match = _YEAR.search(title)
    return int(match.group(1)) if match else None


def strip_year(title: str) -> str:
    return _YEAR.sub('', title).strip() or title


def entry_year(entry: dict) -> Optional[int]:
    return int(entry['aired_from'][:4]) if entry.get('aired_from') else None


def duration_ratio(images: Optional[int], entry: dict) -> Optional[float]:
    """Screenshot-derived running time over the MAL running time (all episodes of the entry)."""
    if not images or not entry.get('duration_sec'):
        return None
    return (images / SHOTS_PER_SECOND) / (entry['duration_sec'] * max(entry.get('episodes') or 1, 1))


def mal_candidates(sources: Sources, title: str) -> List[dict]:
    """MAL search hits for the title without its year, and without a trailing part or season marker."""
    plain = strip_year(title)
    found = sources.mal_search(plain)
    base = base_title(plain)
    if base != plain:
        known = {c['mal_id'] for c in found}
        found = found + [c for c in sources.mal_search(base) if c['mal_id'] not in known]
    return found[:10]


def anilist_candidates(sources: Sources, title: str) -> List[dict]:
    try:
        return sources.anilist_search(strip_year(title))[:5]
    except RuntimeError:
        return []


def closeness(title: str, entry: dict) -> float:
    plain = strip_year(title)
    return max((similarity(plain, t) for t in all_titles(entry)), default=0.0)


def relevant(title: str, entry: dict) -> bool:
    """Whether a search hit is close enough to the title to be worth a model's time."""
    score = closeness(title, entry)
    if score >= RELEVANT_SIMILARITY:
        return True
    year, hit_year = movie_year(title), entry_year(entry)
    if score < WEAK_SIMILARITY:
        return False
    return year is None or bool(hit_year and abs(hit_year - year) <= 1)


def rule_decide(title: str, cands: List[dict], images: Optional[int]) -> Optional[int]:
    """The one entry the movie is beyond doubt; None whenever anything leaves room for doubt.

    Only when the title carries a year, exactly one hit has the title (without the year) as its primary or English
    title up to case and punctuation, that hit first aired within a year of it, and the gallery is as long as the
    MAL running time. Everything else goes to the judges.
    """
    year = movie_year(title)
    if year is None:  # old titles carry no year; without one the title alone has fooled the rule before
        return None
    want = normalize(strip_year(title))
    hits = [c for c in cands if want and want in {normalize(c.get('title')), normalize(c.get('english'))}]
    if len({c['mal_id'] for c in hits}) != 1:
        return None
    hit = hits[0]
    if entry_year(hit) is None or abs(entry_year(hit) - year) > 1:
        return None
    ratio = duration_ratio(images, hit)
    if ratio is None or not RULE_RATIO[0] <= ratio <= RULE_RATIO[1]:
        return None
    return hit['mal_id']


def guard(sources: Sources, title: str, ids: List[int]) -> List[str]:
    """Problems with the chosen entries: unreadable, a title far from all of them, a year that fits none."""
    entries = [sources.mal_entry(i) for i in ids]
    if any('error' in e for e in entries):
        raise UpstreamUnavailable(f'MAL entries {[e["mal_id"] for e in entries if "error" in e]} could not be read')
    issues = []
    best = max((max(similarity(strip_year(title), t), similarity(base_title(strip_year(title)), t))
                for e in entries for t in all_titles(e)), default=0.0)
    if best < 0.45:
        issues.append(f'low title similarity {best:.2f}')
    year = movie_year(title)
    years = [y for y in (entry_year(e) for e in entries) if y]
    if year and years and min(abs(y - year) for y in years) > 1:
        issues.append(f'year {year} fits none of the chosen entries ({years})')
    return issues


def _answer_issues(sources: Sources, title: str, answer: dict, seen: Set[int]) -> List[str]:
    if answer.get('verdict') not in ('match', 'multi'):
        return []
    ids = [int(x) for x in answer.get('mal_ids') or [] if str(x).isdigit()]
    issues = []
    if [i for i in ids if i not in seen]:
        issues.append(f'ids never seen in tool output: {[i for i in ids if i not in seen]}')
    years = [y for y in (entry_year(sources.mal_entry(i)) for i in ids) if y]
    year = movie_year(title)
    if year and years and min(abs(y - year) for y in years) > 1:
        issues.append(f'year {year} vs MAL {years}')
    return issues


def judge_movie(client: LlmClient, toolbox: ToolBox, model: str, title: str, images: Optional[int],
                mal: List[dict], al: List[dict], max_tools: int = 6) -> dict:
    """One model decides, with tools and one correction round for a fixable discrepancy.

    Returns ``{'answer': dict or None, 'seen': ids shown, 'tools': int, 'repairs': int}``.
    """
    sources = toolbox.sources
    seen: Set[int] = {c['mal_id'] for c in mal} | {c['idMal'] for c in al if c.get('idMal')}
    user = json.dumps(dict(
        fancaps_title=title, fancaps_screenshot_count=images,
        rough_running_time_minutes=round(images / SHOTS_PER_SECOND / 60) if images else None,
        mal_mirror_candidates=mal, anilist_candidates=al), ensure_ascii=False)
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]
    tools_used, repairs, corrected, budget_told, final = 0, 0, False, False, None
    for _ in range(max_tools + 8):
        offer = tools_used < max_tools
        if not offer and not budget_told:
            budget_told = True
            messages.append({'role': 'user', 'content': 'Tool budget used up. Give the final JSON answer now.'})
        reply = client.chat(model, messages, toolbox.specs() if offer else None, max_tokens=4000)
        message = reply['choices'][0]['message']
        calls = (message.get('tool_calls') or []) if offer else []
        if calls:
            messages.append({'role': 'assistant', 'content': message.get('content') or '', 'tool_calls': calls})
            messages.extend(run_tool_calls(toolbox, calls, seen))
            tools_used += len(calls)
            continue
        final = first_json(message.get('content') or '')
        if schema_ok(final) and not corrected:
            issues = _answer_issues(sources, title, final, seen)
            if issues:
                corrected = True
                messages.append({'role': 'assistant', 'content': message.get('content') or ''})
                messages.append({'role': 'user', 'content':
                                 'Automatic check failed: ' + '; '.join(issues) + '. Check the entries again '
                                 '(year, sequels, remakes, parts) and give the final JSON again. If the evidence '
                                 'really supports your answer, keep it and say why.'})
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


def _result(verdict: str, reason: str, method: str, **extra) -> dict:
    base = dict(verdict=verdict, reason=reason, method=method, mal_ids=[], candidate_mal_ids=[], tools=0,
                images=None, ratio=None)
    base.update(extra)
    return base


def decide(sources: Sources, client: Optional[LlmClient], title: str,
           count_images: Callable[[], int], previous: Optional[dict] = None) -> dict:
    """The verdict on one movie: ``verdict`` (include / skip / pending), ``reason``, ``method``, ``mal_ids``,
    ``candidate_mal_ids``, ``images`` (None when the gallery was never counted) and ``ratio``.

    :param count_images: Reads the exact screenshot count; called at most once and only when the title has a
        close hit, so the movies nobody could confuse with an anime cost no request to Fancaps.
    :param previous: The ledger entry of an earlier verdict that may stand again. A movie the models found not
        on MAL stays skipped, without asking them again, while the search still returns the same close hits.
    :raises RuntimeError: MAL could not be searched or read; the movie is not recorded and is tried again.
    """
    cands = mal_candidates(sources, title)
    near_hits = sorted((c for c in cands if relevant(title, c)), key=lambda c: -closeness(title, c))
    if not near_hits:
        return _result('skip', 'no_similar_title', 'rule')
    near = [c['mal_id'] for c in near_hits][:3]
    if (previous and previous.get('verdict') == 'skip' and previous.get('reason') == 'not_on_mal'
            and sorted(previous.get('candidate_mal_ids') or []) == sorted(near)):
        return _result('skip', 'not_on_mal', 'agent', candidate_mal_ids=near)
    images = count_images()
    chosen = rule_decide(title, cands, images)
    if chosen is not None:
        ratio = duration_ratio(images, next(c for c in cands if c['mal_id'] == chosen))
        return _result('include', 'title_and_year', 'rule', mal_ids=[chosen], images=images, ratio=ratio)
    if client is None:
        return _result('pending', 'llm_unavailable', 'rule', candidate_mal_ids=near, images=images)
    toolbox = ToolBox(sources)
    al = anilist_candidates(sources, title)
    answers = [judge_movie(client, toolbox, model, title, images, cands, al) for model in client.models]
    tools = sum(a['tools'] for a in answers)
    verdicts = [(a['answer'] or {}).get('verdict') for a in answers]
    if all(v == 'not_on_mal' for v in verdicts):
        return _result('skip', 'not_on_mal', 'agent', candidate_mal_ids=near, tools=tools, images=images)
    # an id the model was never shown came from its memory; such an answer counts as no answer
    sets = [[i for i in answer_ids(a)] if set(answer_ids(a)) <= a['seen'] else [] for a in answers]
    if all(sets) and set(sets[0]) == set(sets[1]):
        ids = sets[0]
        problems = guard(sources, title, ids)
        if problems:
            return _result('pending', f'guard: {problems[0]}'[:200], 'agent', candidate_mal_ids=ids, tools=tools,
                           images=images)
        ratio = duration_ratio(images, sources.mal_entry(ids[0])) if len(ids) == 1 else None
        return _result('include', 'judges_agree', 'agent', mal_ids=ids, tools=tools, images=images, ratio=ratio)
    ids = sorted({i for s in sets for i in s})
    reason = 'judges_disagree' if any(sets) else 'unsettled'
    return _result('pending', reason, 'agent', candidate_mal_ids=ids or near, tools=tools, images=images)
