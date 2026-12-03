"""The ledger: what is known about every movie of the site, and when it has to be looked at again.

It lives in ``meta.json`` of the dataset, next to the table it accounts for, and travels in the same commit.
Each movie has one entry::

    title, url                 as the site lists them
    verdict                    include | skip | pending
    reason, method             why (rule / agent) -- kept so a verdict is never decided twice for nothing
    mal_ids, candidate_mal_ids the entries taken in / the closest ones when it is not settled
    input_hash                 hash of the title; a renamed movie is decided again
    pipeline_version           bumping it makes every movie be decided again
    checked_at                 when the verdict was made
    pages, last, probed_at     the gallery as the last page described it, and when
    ratio                      rough running time of the gallery over the MAL length (None when not known)
    rows                       rows of this movie in ``movies.parquet`` (0 until it has been read)

A verdict says something about MAL at a point in time, so only an ``include`` is trusted for long; a ``skip``
of a recent movie is looked at every week, because MAL is often late, and an old one every few months.
"""
import datetime
import hashlib
from typing import Dict, Optional

#: 2: the deterministic rule was made strict; movies it took in under version 1 are decided again.
PIPELINE_VERSION = 2
COMPATIBLE_VERSION = 1
OLD_RULE = 'taken in by the old, looser rule'
VERDICTS = ('include', 'skip', 'pending')
TIME_FORMAT = '%Y-%m-%dT%H:%M:%SZ'
#: A skipped movie this young is rechecked as often as an unsettled one; MAL lists a film a few months late.
#: A movie without a year in its title is an old one and is not recent.
RECENT_YEARS = 1


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(TIME_FORMAT)


def age_days(stamp: Optional[str], at: Optional[datetime.datetime] = None) -> Optional[float]:
    if not stamp:
        return None
    then = datetime.datetime.strptime(stamp, TIME_FORMAT).replace(tzinfo=datetime.timezone.utc)
    return ((at or datetime.datetime.now(datetime.timezone.utc)) - then).total_seconds() / 86400


def input_hash(title: str) -> str:
    return hashlib.sha1(title.encode('utf-8')).hexdigest()[:16]


def recheck_reason(prev: Optional[dict], current_hash: str, year: Optional[int], this_year: int,
                   recheck_days: float, full_recheck_days: float) -> Optional[str]:
    """Why a movie has to be decided again, or None when its last verdict still stands."""
    if prev is None:
        return 'new'
    if prev.get('input_hash') != current_hash:
        return 'renamed'
    version = prev.get('pipeline_version') or 0
    if version < COMPATIBLE_VERSION:
        return 'new pipeline version'
    if prev.get('method') == 'rule' and prev.get('verdict') == 'include' and version < PIPELINE_VERSION:
        return OLD_RULE
    age = age_days(prev.get('checked_at'))
    if age is None:
        return 'never decided'
    verdict = prev.get('verdict')
    if verdict == 'pending' and age >= recheck_days:
        return f'pending verdict is {age:.1f} days old'
    if verdict == 'skip':
        recent = year is not None and year >= this_year - RECENT_YEARS
        if recent and age >= recheck_days:
            return f'skip verdict of a recent movie is {age:.1f} days old'
    if age >= full_recheck_days:
        return f'{verdict} verdict is {age:.0f} days old'
    return None


def probe_due(prev: dict, probe_days: float) -> bool:
    """Whether the gallery of an included movie is looked at again: never read, or probed long ago."""
    if prev.get('verdict') != 'include':
        return False
    if not prev.get('rows'):
        return True
    age = age_days(prev.get('probed_at'))
    return age is None or age >= probe_days


def length_class(ratio: Optional[float]) -> Optional[str]:
    """``ok`` when the gallery is about as long as the MAL entry, ``short`` or ``long`` otherwise."""
    if ratio is None:
        return None
    return 'ok' if 0.7 <= ratio <= 1.3 else ('short' if ratio < 0.7 else 'long')


def summarize(ledger: Dict[str, dict]) -> dict:
    verdicts = {v: 0 for v in VERDICTS}
    reasons: Dict[str, int] = {}
    lengths: Dict[str, int] = {}
    for e in ledger.values():
        verdicts[e['verdict']] += 1
        key = f'{e["verdict"]}:{e["reason"].split(":")[0]}'
        reasons[key] = reasons.get(key, 0) + 1
        if e['verdict'] == 'include':
            lengths[length_class(e.get('ratio')) or 'unknown'] = lengths.get(
                length_class(e.get('ratio')) or 'unknown', 0) + 1
    return dict(movies=len(ledger), verdicts=verdicts, reasons=dict(sorted(reasons.items())),
                length=dict(sorted(lengths.items())),
                rows=sum(e.get('rows') or 0 for e in ledger.values()))
