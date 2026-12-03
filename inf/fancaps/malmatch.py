"""Match every Fancaps anime show and episode to MyAnimeList, published as ``deepghs/fancaps_index_malmatch``.

Fancaps knows shows by its own ids and episodes by their position in a show; MyAnimeList (MAL) splits
seasons, split cours, OVAs and specials into separate entries that number their own episodes. The job maps
the two exactly::

    fancaps bangumi_id  ->  mal_ids: List[int]                       (several for franchises MAL splits, none if
                                                                       MAL has no entry)
    fancaps episode_id  ->  List[(mal_anime_id, mal_episode_id)]     (several for a merged upload,
                                                                       (mal_anime_id, None) when the show is on
                                                                       MAL but that episode is not)

Nothing is guessed. An answer is ``exact`` only when deterministic checks and two independently prompted
language models agree; otherwise it stays ``unresolved`` and is looked at again on the next run, because
a missing MAL entry is usually just MAL being late.

A run reads the shows from ``deepghs/fancaps_index``, decides which of them need work (new, changed since
the last verdict, still unresolved, airing, or a verdict older than ``--full-recheck-days``), matches them
with a pool of workers, and commits to the target repository every ``--deploy-span`` while results keep
arriving. A commit is built from one in-memory store and audited from the staged files before it is sent, see
:mod:`inf.fancaps.mal.audit`; a run that finds nothing to do commits nothing. The supporting code lives in
:mod:`inf.fancaps.mal`.

Configuration is read from the environment so that no site, model name or key lives in the repository::

    MALMATCH_LLM_BASE_URL     OpenAI-compatible endpoint, ``.../v1``
    MALMATCH_LLM_API_KEY      its key
    MALMATCH_LLM_MODELS       exactly two model names separated by a comma, used as two independent judges
    MALMATCH_SEARCH_URL       optional web search endpoint (POST ``{"query", "count"}``)
    MALMATCH_SEARCH_API_KEY   optional key of the search endpoint
    HF_TOKEN                  hub token with write access to the target dataset

Run it with ``python -m inf.fancaps.malmatch``.
"""
import datetime
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Dict, List, Optional, Tuple

import click
from ditk import logging
from hbutils.system import TemporaryDirectory
from huggingface_hub import snapshot_download

from inf.utils.duration import duration_type
from inf.utils.safe import configure_hf_http_backend
from .mal.audit import audit_tree
from .mal.config import ConfigError, load_llm_config
from .mal.covers import CoverStore
from .mal.inputs import (attach_shots, cache_dir_for, input_hash, load_counts_file, load_episode_counts, load_shows)
from .mal.llm import LlmClient
from .mal.matcher import match_show
from .mal.net import COUNTERS
from .mal.remote import RemoteRepo
from .mal.render import RENDER_VERSION
from .mal.snapshot import build_snapshot, drifted_pages
from .mal.sources import Sources
from .mal.conflicts import resolve_conflicts
from .mal.review import applied, load_reviews, overridden, review_for
from .mal.review import outcome as review_outcome
from .mal.tables import (COMPATIBLE_VERSION, PIPELINE_VERSION, Store, Tables, bangumi_row, episode_rows, mal_records,
                         referenced_ids)

DEFAULT_REPOSITORY = 'deepghs/fancaps_index_malmatch'
DEFAULT_SOURCE = 'deepghs/fancaps_index'
_AIRING = ('Currently Airing', 'Not yet aired')


class AuditFailed(RuntimeError):
    """A staged commit is not consistent with itself; it was not sent."""


class CommitFailed(RuntimeError):
    """The hub did not take a commit. Nothing is lost: the results stay in memory for the next attempt."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _age_days(checked_at: str) -> float:
    then = datetime.datetime.strptime(checked_at, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    return (datetime.datetime.now(datetime.timezone.utc) - then).total_seconds() / 86400


def recheck_reason(prev: Optional[dict], current_hash: str, airing: bool, recheck_days: float,
                   full_recheck_days: float) -> Optional[str]:
    """Why a show needs matching again, or None when its last verdict still stands.

    Only an exact verdict of an entry that is not airing is trusted for long. Everything else (partial,
    unresolved, not on MAL, airing) is a statement about MAL at a point in time and is looked at again.
    """
    if prev is None:
        return 'new'
    if prev['input_hash'] != current_hash:
        return 'changed on Fancaps'
    version = prev['pipeline_version'] or 0
    if version < COMPATIBLE_VERSION:
        return 'new pipeline version'
    if (prev.get('method') or '').startswith('rule') and version < PIPELINE_VERSION:
        return 'decided by the old, looser rule'
    age = _age_days(prev['checked_at'])
    if prev['status'] != 'exact' and age >= recheck_days:
        return f'{prev["status"]} verdict is {age:.1f} days old'
    if airing and age >= recheck_days:
        return 'entry is airing'
    if age >= full_recheck_days:
        return f'verdict is {age:.0f} days old'
    return None


REVIEW_DUE = 'reviewed by hand'
REVIEW_RECHECK = 'reviewed not on MAL, asked again'


def plan_work(shows: List[dict], store: Store, recheck_days: float, full_recheck_days: float,
              only: Optional[List[int]], reviews: Optional[Dict[int, dict]] = None) -> List[Tuple[dict, str, str]]:
    """``[(show, reason, input_hash)]``, the shows reviewed by hand first, then newest first.

    A show reviewed by hand (see :mod:`inf.fancaps.mal.review`) takes the review instead of the judges, and is
    not decided again, except that a review finding no MAL entry is put to the judges after ``full_recheck_days``.
    """
    todo = []
    for show in sorted(shows, key=lambda s: s['id'], reverse=True):
        h = input_hash(show)
        if only and show['id'] not in only:
            continue
        prev = store.bangumi.get(show['id'])
        review = review_for(reviews or {}, show)
        if review is not None and not overridden(prev, review):
            if not applied(prev, review) or prev['input_hash'] != h:
                todo.append((show, REVIEW_DUE, h))
            elif review['verdict'] == 'not_on_mal' and _age_days(prev['checked_at']) >= full_recheck_days:
                todo.append((show, REVIEW_RECHECK, h))
            continue
        if only:
            todo.append((show, 'requested', h))
            continue
        airing = bool(prev) and any((store.anime.get(i) or {}).get('status') in _AIRING
                                    for i in prev['mal_ids'] + prev['candidate_mal_ids'])
        reason = recheck_reason(prev, h, airing, recheck_days, full_recheck_days)
        if reason:
            todo.append((show, reason, h))
    # reviews take no time and settle claims other shows are checked against, so they go first
    todo.sort(key=lambda t: t[1] != REVIEW_DUE)
    return todo


def check_revision(repository: str, revision: str, recheck_days: float, full_recheck_days: float) -> bool:
    """Audit the complete state of one commit and say what a run resuming from it would do.

    Every commit has to be a valid place to resume from: the resume state is the tables of the commit itself.
    This downloads the commit, runs the same audit a commit passes before it is sent, loads the state the way
    a run does, and counts the shows that would be matched again for their age or status. Read-only.
    """
    configure_hf_http_backend()
    with TemporaryDirectory() as tree:
        snapshot_download(repo_id=repository, repo_type='dataset', revision=revision, local_dir=tree)
        problems = audit_tree(tree, set())
        for problem in problems:
            logging.error(f'AUDIT: {problem}')
        store = Store.from_tables(Tables.read(tree))
        due = {}
        for row in store.bangumi.values():
            airing = any((store.anime.get(i) or {}).get('status') in _AIRING
                         for i in row['mal_ids'] + row['candidate_mal_ids'])
            reason = recheck_reason(row, row['input_hash'], airing, recheck_days, full_recheck_days)
            if reason:
                key = reason.split(' verdict')[0] if 'verdict' in reason else reason
                due[key] = due.get(key, 0) + 1
        by_status = {}
        for row in store.bangumi.values():
            by_status[row['status']] = by_status.get(row['status'], 0) + 1
        logging.info(f'Commit {revision[:12]}: {len(store.bangumi):,} shows {by_status}; '
                     f'{"consistent" if not problems else f"{len(problems)} problems"}; a run resuming from it '
                     f'would match again, besides new and changed shows: {due or "nothing"}.')
    return not problems


def sync(repository: str, source_repository: str, workers: int, deploy_span: float,
         max_time_limit: Optional[float], recheck_days: float, full_recheck_days: float,
         max_shows: Optional[int], only: Optional[List[int]], counts_file: Optional[str], dry_run: bool,
         output_dir: Optional[str], max_consecutive_errors: int, private: bool, refresh_pages: bool = False,
         entry_refresh_days: float = 30.0, max_entry_refresh: int = 1000, max_commit_failures: int = 6):
    configure_hf_http_backend()
    config = load_llm_config()
    sources = Sources(config)
    client = LlmClient(config)
    remote = RemoteRepo(repository, dry_run=dry_run)
    exists = remote.ensure(private=private)
    if exists:
        remote.refresh()
    started = time.time()
    failed = False

    with TemporaryDirectory() as work:
        shows, revision = load_shows(source_repository, cache_dir_for(work))
        counts = load_counts_file(counts_file) if counts_file else load_episode_counts(source_repository, revision)
        attach_shots(shows, counts)
        logging.info(f'Source {source_repository} at {revision[:8]}: {len(shows):,} shows.')

        state_dir = os.path.join(work, 'state')
        os.makedirs(state_dir, exist_ok=True)
        state_tables = Tables.read(state_dir) if exists and remote.download_state(state_dir) else None
        store = Store.from_tables(state_tables) if state_tables else Store()
        logging.info(f'Starting from {len(store.bangumi):,} recorded shows.')
        tree = os.path.join(work, 'tree')
        os.makedirs(tree, exist_ok=True)
        identity = dict(repository=repository, endpoint=remote.client.endpoint, render_version=RENDER_VERSION)
        previous = {}
        if os.path.exists(os.path.join(state_dir, 'meta.json')):
            with open(os.path.join(state_dir, 'meta.json'), 'r') as f:
                previous = json.load(f).get('render', {})
        covers = CoverStore(tree, remote.paths('covers/'))

        reviews = load_reviews()
        todo = plan_work(shows, store, recheck_days, full_recheck_days, only, reviews)
        if max_shows is not None:
            todo = todo[:max_shows]
        reasons: Dict[str, int] = {}
        for _, reason, _ in todo:
            key = reason.split(' verdict')[0] if 'verdict' in reason else reason
            reasons[key] = reasons.get(key, 0) + 1
        logging.info(f'{len(todo):,} shows to match: {reasons}')

        batch = {'shows': 0, 'by_status': {}}
        # the pages of a commit are rendered for one repository on one hub; when either or the page shape
        # changed, every page is rewritten even if no show needs matching
        stale = bool(previous) and any(previous.get(k, 1 if k == 'render_version' else None) != v
                                       for k, v in identity.items())
        if stale:
            logging.info(f'The pages on the hub were rendered for {previous}, now {identity}: rewriting them.')
        elif previous and state_tables:
            # the pages are a function of the tables; if the hub holds pages that are not what its own tables
            # render to (a table or a page edited by hand, a change of the rendering), rewrite them all
            drift = drifted_pages(state_tables, previous, remote.files)
            if drift:
                logging.info(f'{len(drift):,} pages on the hub are not what its tables render to, for example '
                             f'{drift[:3]}: rewriting them.')
                stale = True
        if refresh_pages and not stale:
            logging.info('Rewriting every page as requested.')
            stale = True
        state = {'dirty': stale, 'last_deploy': time.time(), 'snapshot': None}

        def work_one(show: dict, h: str, reason: str) -> dict:
            review = review_for(reviews, show)
            if reason == REVIEW_DUE and review is not None:
                outcome = review_outcome(show, review)
            else:
                outcome = match_show(sources, client, show)
                if reason == REVIEW_RECHECK and review is not None:
                    if outcome['status'] == 'exact':  # MyAnimeList added the show since the review
                        outcome['note'] = (f'MyAnimeList added the show after the review of {review["reviewed_at"]}; '
                                           f'{outcome.get("note") or ""}').strip('; ')
                    else:  # the review stands; asked again after the next interval
                        outcome = review_outcome(show, review)
            records = {}
            # a candidate is only a hint: one that cannot be read is dropped, while an unreadable entry that an
            # exact episode points to fails the show (it is not recorded and is tried again next run)
            required = {a for e in outcome['episodes'].values() for a, _ in e['pairs'] or []} | set(outcome['mal_ids'])
            outcome['candidate_mal_ids'] = [c for c in outcome['candidate_mal_ids']
                                            if c in required or 'error' not in sources.mal_entry(c)]
            for mal_id in referenced_ids(outcome):
                entry = sources.mal_entry(mal_id)
                if 'error' in entry:
                    raise RuntimeError(f'MAL {mal_id} could not be read')
                anime, episodes = mal_records(entry)  # the entry carries the time it was sampled
                got = covers.ensure(mal_id, entry.get('cover_url'))
                if got:
                    anime['cover_path'], anime['cover_sha256'] = got
                records[mal_id] = (anime, episodes)
            return dict(show=show, outcome=outcome, records=records, hash=h, checked_at=_now())

        def apply(result: dict):
            show, outcome = result['show'], result['outcome']
            store.put_show(bangumi_row(show, outcome, result['hash'], result['checked_at'], PIPELINE_VERSION),
                           episode_rows(show, outcome))
            for anime, episodes in result['records'].values():
                store.put_anime(anime, episodes)
            batch['shows'] += 1
            batch['by_status'][outcome['status']] = batch['by_status'].get(outcome['status'], 0) + 1
            state['dirty'] = True

        def deploy(reason: str):
            render_meta = dict(generated_at=_now(), source_repo=source_repository, source_revision=revision,
                               source_shows=len(shows), **identity)
            cover_files = covers.local_files()
            # the conflict pass works on a copy: a claim taken back because another show still held a stale
            # claim comes back at the next commit once that show has been decided again in this run
            view = store.view()
            taken = resolve_conflicts(view)
            if taken:
                logging.warning(f'{sum(taken.values())} episodes of {len(taken)} shows claimed MAL episodes another '
                                f'show also claims; they are unresolved until reviewed: {sorted(taken)[:20]}')
            snapshot = build_snapshot(view, tree, render_meta, cover_files, covers.remote_paths)
            problems = audit_tree(tree, covers.remote_paths | set(cover_files))
            if problems:
                for problem in problems:
                    logging.error(f'AUDIT: {problem}')
                raise AuditFailed(f'{len(problems)} problems in the staged commit; nothing was sent')
            plan = remote.plan(snapshot.files, snapshot.keep)
            total = len(store.bangumi)
            parts = ', '.join(f'{n} {s}' for s, n in sorted(batch['by_status'].items())) or 'no new results'
            message = (f'Match {batch["shows"]} shows ({parts}), {total} of {len(shows)} shows done'
                       if batch['shows'] else f'Refresh pages, {total} of {len(shows)} shows done')
            logging.info(f'COMMIT ({reason}): {message}; {len(plan["changed"])} changed, '
                         f'{len(plan["deleted"])} deleted files.')
            try:
                oid = remote.commit(snapshot.files, plan, message)
            except Exception as err:
                raise CommitFailed(repr(err)[:300]) from err
            if oid:  # the hub's state is the truth, covers that this commit deleted must not be assumed present
                covers.remote_paths = remote.paths('covers/')
            elif dry_run:
                covers.remote_paths |= set(cover_files)
            if output_dir:
                import shutil
                shutil.rmtree(output_dir, ignore_errors=True)
                shutil.copytree(tree, output_dir)
            state.update(dirty=False, last_deploy=time.time(), snapshot=snapshot)
            batch.update(shows=0, by_status={})

        # Entries written before the payload was kept have no raw_json and are fetched again in full. Beyond those,
        # an entry sampled longer ago than --entry-refresh-days is fetched again (scores, ranks and episode lists
        # move), oldest first, at most --max-entry-refresh per run. No show is matched again for this.
        referenced = set(store.referenced())
        legacy = sorted(i for i in referenced if store.anime[i].get('raw_json') is None)
        aged = []
        if entry_refresh_days > 0:
            aged = sorted((i for i in referenced if store.anime[i].get('raw_json') is not None
                           and _age_days(store.anime[i]['fetched_at']) >= entry_refresh_days),
                          key=lambda i: store.anime[i]['fetched_at'])[:max_entry_refresh]
        due = legacy + aged
        if due:
            logging.info(f'Fetching {len(legacy):,} entries without a payload and {len(aged):,} sampled more than '
                         f'{entry_refresh_days:g} days ago.')
            done = 0
            with ThreadPoolExecutor(workers) as refresher:
                for mal_id, entry in zip(due, refresher.map(sources.mal_entry, due)):
                    if 'error' in entry:
                        logging.warning(f'MAL {mal_id} could not be fetched: {entry["error"]}')
                        continue
                    anime, episodes = mal_records(entry)
                    got = covers.ensure(mal_id, entry.get('cover_url'))
                    if got:
                        anime['cover_path'], anime['cover_sha256'] = got
                    store.put_anime(anime, episodes)
                    done += 1
                    state['dirty'] = True
                    if done % 500 == 0:
                        logging.info(f'Fetched {done:,} of {len(due):,} entries.')
            logging.info(f'Fetched {done:,} entries.')
            if state['dirty']:
                try:
                    deploy('entries fetched again')
                except CommitFailed as err:
                    logging.error(f'Commit failed, the fetched entries stay in memory: {err}')

        pending = iter(todo)
        inflight: Dict = {}
        errors = consecutive = commit_failures = 0
        stop = False

        def refill(pool):
            # a commit blocks this loop for minutes; shows queued beyond the running ones keep the workers busy
            while not stop and len(inflight) < workers * 3:
                item = next(pending, None)
                if item is None:
                    return
                show, reason, h = item
                inflight[pool.submit(work_one, show, h, reason)] = show

        try:
            with ThreadPoolExecutor(workers) as pool:
                refill(pool)
                while inflight:
                    done, _ = wait(list(inflight), timeout=30, return_when=FIRST_COMPLETED)
                    for future in done:
                        show = inflight.pop(future)
                        try:
                            apply(future.result())
                            consecutive = 0
                        except Exception as err:  # one show failing must not stop the run; it is retried next time
                            errors += 1
                            consecutive += 1
                            COUNTERS.bump('show_errors')
                            logging.error(f'Show {show["id"]} ({show["title"]!r}) failed: {err!r}')
                    if consecutive >= max_consecutive_errors and not stop:
                        stop, failed = True, True
                        logging.error(f'{consecutive} shows failed in a row, stop scheduling.')
                    if max_time_limit is not None and time.time() - started >= max_time_limit and not stop:
                        stop = True
                        logging.info('Time limit reached, stop scheduling; the rest waits for the next run.')
                    if state['dirty'] and time.time() - state['last_deploy'] >= deploy_span:
                        try:
                            deploy('interval')
                            commit_failures = 0
                        except CommitFailed as err:
                            # the results are still in memory: try again after the next interval
                            commit_failures += 1
                            state['last_deploy'] = time.time()
                            logging.error(f'Commit failed ({commit_failures} in a row), will retry: {err}')
                            if commit_failures >= max_commit_failures and not stop:
                                stop, failed = True, True
                                logging.error('The hub keeps refusing commits, stop scheduling.')
                    refill(pool)
            if state['dirty']:
                for attempt in range(1, 4):  # the last results are only in memory: do not give up at once
                    try:
                        deploy('final')
                        break
                    except CommitFailed as err:
                        logging.error(f'Final commit failed ({attempt}/3): {err}')
                        time.sleep(60 * attempt)
                else:
                    failed = True
        except AuditFailed as err:
            logging.error(str(err))
            failed = True

        snapshot = state['snapshot']
        if snapshot is not None and not dry_run:
            differences = remote.verify(snapshot.files, snapshot.keep)
            if differences:
                for item in differences[:20]:
                    logging.error(f'VERIFY: {item}')
                failed = True
            else:
                logging.info('The repository on the hub matches the last committed state file for file.')
        by_status = {}
        for row in store.bangumi.values():
            by_status[row['status']] = by_status.get(row['status'], 0) + 1
        logging.info(f'Done in {(time.time() - started) / 60:.1f} min: {len(store.bangumi):,} of {len(shows):,} shows '
                     f'recorded {by_status}, {errors} show errors, counters {COUNTERS.snapshot()}.')
    if failed:
        sys.exit(1)


@click.command()
@click.option('-r', '--repository', type=str, envvar='MALMATCH_REPOSITORY', default=DEFAULT_REPOSITORY,
              show_default=True, help='Dataset repository to publish to.')
@click.option('--source-repository', type=str, default=DEFAULT_SOURCE, show_default=True,
              help='The Fancaps index to read shows from.')
@click.option('-w', '--workers', type=int, default=12, show_default=True, help='Shows matched at the same time.')
@click.option('-s', '--deploy-span', type=duration_type(), default='5m', show_default=True,
              help='Minimum interval between two commits while results keep arriving.')
@click.option('-t', '--max-time-limit', type=duration_type(), default='5h', show_default=True,
              help='Stop scheduling shows after this long.')
@click.option('--recheck-days', type=float, default=6.5, show_default=True,
              help='Match a show again when its last verdict was not exact (or its entry is airing) and is older.')
@click.option('--full-recheck-days', type=float, default=90.0, show_default=True,
              help='Match even an exact show again when its verdict is older than this.')
@click.option('-n', '--max-shows', type=int, default=None, help='Stop after this many shows (smoke runs).')
@click.option('-i', '--show-id', 'only', type=int, multiple=True, help='Match only these Fancaps show ids.')
@click.option('--counts-file', type=str, default=None,
              help='Read screenshot counts from this json file instead of the index (smoke runs).')
@click.option('--max-consecutive-errors', type=int, default=30, show_default=True,
              help='Stop scheduling after this many failed shows in a row (upstream outage).')
@click.option('--public/--private', default=False, help='Visibility of the repository when it is created.')
@click.option('--check-revision', 'check_revision_id', type=str, default=None,
              help='Audit this commit of the repository (a hash, or main) and report what a run resuming '
              'from it would do; matches nothing.')
@click.option('--entry-refresh-days', type=float, default=30.0, show_default=True,
              help='Fetch a MAL entry again when it was sampled longer ago than this (0 turns it off).')
@click.option('--max-entry-refresh', type=int, default=1000, show_default=True,
              help='At most this many entries fetched again for their age in one run.')
@click.option('--refresh-pages', is_flag=True, default=False,
              help='Rewrite every page from the tables even when nothing else needs doing.')
@click.option('--dry-run', is_flag=True, default=False, help='Build and audit everything, upload nothing.')
@click.option('--output-dir', type=str, default=None, help='Copy the files of the last commit here.')
def cli(repository, source_repository, workers, deploy_span, max_time_limit, recheck_days, full_recheck_days,
        max_shows, only, counts_file, max_consecutive_errors, public, check_revision_id, entry_refresh_days,
        max_entry_refresh, refresh_pages, dry_run, output_dir):
    logging.try_init_root(logging.INFO)
    if check_revision_id:
        sys.exit(0 if check_revision(repository, check_revision_id, recheck_days, full_recheck_days) else 1)
    try:
        sync(repository=repository, source_repository=source_repository, workers=workers, deploy_span=deploy_span,
             max_time_limit=max_time_limit, recheck_days=recheck_days, full_recheck_days=full_recheck_days,
             max_shows=max_shows, only=list(only) or None, counts_file=counts_file, dry_run=dry_run,
             output_dir=output_dir, max_consecutive_errors=max_consecutive_errors, private=not public,
             refresh_pages=refresh_pages, entry_refresh_days=entry_refresh_days, max_entry_refresh=max_entry_refresh)
    except ConfigError as err:
        logging.error(str(err))
        sys.exit(2)


if __name__ == '__main__':
    cli()
