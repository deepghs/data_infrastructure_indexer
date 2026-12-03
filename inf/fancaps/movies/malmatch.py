"""Map every Fancaps movie to MyAnimeList, published as ``deepghs/fancaps_anime_movies_malmatch``.

The movies section of Fancaps has no episodes, so the mapping is one row per movie::

    fancaps movie_id  ->  mal_ids: List[int]   (several where MyAnimeList splits a work into parts, none where
                                                MyAnimeList has no entry)

The deciding is done by the movies index, ``deepghs/fancaps_anime_movies_index`` (:mod:`inf.fancaps.movies.index`):
its ledger holds a verdict on every movie of the site, reached by a deterministic rule or by two independently
prompted judges. This job reads that ledger, fetches the full MyAnimeList entries the verdicts point to (with
their covers), checks every verdict against them with code (:mod:`.mal.verify`), and publishes tables and pages.
It asks no language model anything, so it needs no model credentials and costs a few minutes a week.

A movie is ``exact`` only when the index took it in and the checks pass; ``unresolved`` and ``not_on_mal`` are
observations of the moment, and the index decides them again every week. Every row is a pure function of the
ledger and of the MyAnimeList rows in the tables, so every commit is consistent on its own and is a place to
resume from: the tables are the resume state, nothing is kept elsewhere. A run that finds nothing to do commits
nothing. The pages and the audit are shared in shape with :mod:`inf.fancaps.malmatch`.

Run it with ``python -m inf.fancaps.movies.malmatch``; it needs ``HF_ENDPOINT`` and ``HF_TOKEN``.
"""
import datetime
import json
import os
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Dict, List, Optional, Set

import click
from ditk import logging
from hbutils.system import TemporaryDirectory
from huggingface_hub import snapshot_download
from huggingface_hub.utils import EntryNotFoundError

from inf.fancaps.mal.covers import CoverStore
from inf.fancaps.mal.net import COUNTERS
from inf.fancaps.mal.remote import RemoteRepo
from inf.fancaps.mal.sources import Sources
from inf.fancaps.mal.tables import mal_records
from inf.utils.duration import duration_type
from inf.utils.safe import configure_hf_http_backend, safe_hf_hub_download
from .mal.render import RENDER_VERSION
from .mal.stage import STATE_FILES, audit_tree, build_snapshot, drifted_pages
from .mal.tables import Store, Tables
from .mal.conflicts import resolve_conflicts
from .mal.verify import movie_row, needed_ids

DEFAULT_REPOSITORY = 'deepghs/fancaps_anime_movies_malmatch'
DEFAULT_SOURCE = 'deepghs/fancaps_anime_movies_index'


class AuditFailed(RuntimeError):
    """A staged commit is not consistent with itself; it was not sent."""


class CommitFailed(RuntimeError):
    """The hub did not take a commit. Nothing is lost: the results stay in memory for the next attempt."""


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _age_days(stamp: str) -> float:
    then = datetime.datetime.strptime(stamp, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    return (datetime.datetime.now(datetime.timezone.utc) - then).total_seconds() / 86400


def load_ledger(source_repository: str, work: str, revision: Optional[str] = None, client=None):
    """``(ledger, revision)`` of the movies index: the verdict on every movie, at one commit."""
    client = client or RemoteRepo(source_repository).client
    revision = revision or client.dataset_info(source_repository).sha
    path = safe_hf_hub_download(client, source_repository, 'meta.json', repo_type='dataset', revision=revision,
                                local_dir=work)
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)['movies'], revision


def download_state(remote: RemoteRepo, directory: str) -> bool:
    """Fetch the tables and ``meta.json`` of the head commit; False when the repository has none."""
    if not all(name in remote.files for name in STATE_FILES):
        return False
    for name in STATE_FILES:
        try:
            safe_hf_hub_download(remote.client, remote.repo_id, name, repo_type='dataset', revision=remote.head,
                                 local_dir=directory)
        except EntryNotFoundError:
            return False
    return True


def check_revision(repository: str, revision: str) -> bool:
    """Audit the complete state of one commit. Every commit has to be a valid place to resume from."""
    configure_hf_http_backend()
    with TemporaryDirectory() as tree:
        snapshot_download(repo_id=repository, repo_type='dataset', revision=revision, local_dir=tree)
        problems = audit_tree(tree, set())
        for problem in problems:
            logging.error(f'AUDIT: {problem}')
        store = Store.from_tables(Tables.read(tree))
        by_status: Dict[str, int] = {}
        for row in store.movies.values():
            by_status[row['status']] = by_status.get(row['status'], 0) + 1
        logging.info(f'Commit {revision[:12]}: {len(store.movies):,} movies {by_status}; '
                     f'{"consistent" if not problems else f"{len(problems)} problems"}.')
    return not problems


def sync(repository: str, source_repository: str, source_revision: Optional[str], workers: int, deploy_span: float,
         max_time_limit: Optional[float], entry_refresh_days: float, max_entry_refresh: int,
         only: Optional[List[int]], ledger_file: Optional[str], dry_run: bool, output_dir: Optional[str],
         private: bool, refresh_pages: bool = False, max_commit_failures: int = 6):
    configure_hf_http_backend()
    sources = Sources(None)  # the entries only; no language model is asked anything here
    remote = RemoteRepo(repository, dry_run=dry_run)
    exists = remote.ensure(private=private)
    if exists:
        remote.refresh()
    started = time.time()
    failed = False

    with TemporaryDirectory() as work:
        if ledger_file:
            with open(ledger_file, 'r', encoding='utf-8') as f:
                ledger, revision = json.load(f)['movies'], 'local-file'
        else:
            ledger, revision = load_ledger(source_repository, work, source_revision)
        ledger = {int(k): v for k, v in ledger.items()}
        logging.info(f'Source {source_repository} at {revision[:8]}: {len(ledger):,} movies.')

        state_dir = os.path.join(work, 'state')
        os.makedirs(state_dir, exist_ok=True)
        state_tables = Tables.read(state_dir) if exists and download_state(remote, state_dir) else None
        store = Store.from_tables(state_tables) if state_tables else Store()
        logging.info(f'Starting from {len(store.movies):,} recorded movies and {len(store.anime):,} entries.')
        tree = os.path.join(work, 'tree')
        os.makedirs(tree, exist_ok=True)
        identity = dict(repository=repository, endpoint=remote.client.endpoint, render_version=RENDER_VERSION)
        previous = {}
        if os.path.exists(os.path.join(state_dir, 'meta.json')):
            with open(os.path.join(state_dir, 'meta.json'), 'r') as f:
                previous = json.load(f).get('render', {})
        covers = CoverStore(tree, remote.paths('covers/'))

        stale = bool(previous) and any(previous.get(k, 1 if k == 'render_version' else None) != v
                                       for k, v in identity.items())
        if stale:
            logging.info(f'The pages on the hub were rendered for {previous}, now {identity}: rewriting them.')
        elif previous and state_tables:
            drift = drifted_pages(state_tables, previous, remote.files)
            if drift:
                logging.info(f'{len(drift):,} pages on the hub are not what its tables render to, for example '
                             f'{drift[:3]}: rewriting them.')
                stale = True
        if refresh_pages and not stale:
            logging.info('Rewriting every page as requested.')
            stale = True
        state = {'dirty': stale, 'last_deploy': time.time(), 'snapshot': None, 'batch': 0}

        wanted = [i for i in sorted(ledger, reverse=True) if not only or i in only]
        discarded = sum(1 for e in ledger.values() if e['reason'] == 'not_anime')
        referencing: Dict[int, List[int]] = {}
        for movie_id in wanted:
            for mal_id in needed_ids(ledger[movie_id]):
                referencing.setdefault(mal_id, []).append(movie_id)

        def ready(movie_id: int) -> bool:
            entry = ledger[movie_id]
            return entry['verdict'] != 'include' or all(i in store.anime for i in entry['mal_ids'])

        def settle_all() -> None:
            """Compute every row from the ledger and the entries held (a pure function of both), take back the
            claims two movies share without proof, and record what changed."""
            rows = {}
            for movie_id in wanted:
                if ready(movie_id):
                    rows[movie_id] = movie_row(movie_id, ledger[movie_id], store.anime)
            present = {k: v for k, v in rows.items() if v is not None}
            present.update({k: v for k, v in store.movies.items() if k not in rows and only})
            settled = resolve_conflicts(present)
            for movie_id, row in rows.items():
                changed = store.drop_movie(movie_id) if row is None else store.put_movie(settled[movie_id])
                if changed:
                    state['dirty'] = True
                    state['batch'] += 1

        # a verdict that needs no entry, or whose entries are held, becomes a row at once
        settle_all()
        waiting = [i for i in wanted if not ready(i)]
        missing = sorted({m for i in wanted for m in needed_ids(ledger[i]) if m not in store.anime})
        logging.info(f'{len(wanted) - len(waiting):,} movies settled from what is held; {len(waiting):,} wait for '
                     f'{len(missing):,} MyAnimeList entries.')

        def fetch(mal_id: int):
            entry = sources.mal_entry(mal_id)
            if 'error' in entry:
                raise RuntimeError(f'MAL {mal_id} could not be read: {entry["error"]}')
            anime, episodes = mal_records(entry)
            got = covers.ensure(mal_id, entry.get('cover_url'))
            if got:
                anime['cover_path'], anime['cover_sha256'] = got
            return anime, episodes

        def take(mal_id: int, record):
            store.put_anime(*record)
            state['dirty'] = True
            if referencing.get(mal_id):
                settle_all()

        def deploy(reason: str):
            settle_all()  # rows are a pure function of the ledger and the entries; refresh them all
            render_meta = dict(generated_at=_now(), source_repo=source_repository, source_revision=revision,
                               source_movies=len(ledger), discarded=discarded, **identity)
            cover_files = covers.local_files()
            snapshot = build_snapshot(store, tree, render_meta, cover_files, covers.remote_paths)
            problems = audit_tree(tree, covers.remote_paths | set(cover_files))
            if problems:
                for problem in problems:
                    logging.error(f'AUDIT: {problem}')
                raise AuditFailed(f'{len(problems)} problems in the staged commit; nothing was sent')
            plan = remote.plan(snapshot.files, snapshot.keep)
            by_status: Dict[str, int] = {}
            for row in store.movies.values():
                by_status[row['status']] = by_status.get(row['status'], 0) + 1
            parts = ', '.join(f'{n} {s}' for s, n in sorted(by_status.items()))
            message = f'Match {len(store.movies)} of {len(ledger)} movies ({parts}), {len(store.anime)} entries'
            logging.info(f'COMMIT ({reason}): {message}; {len(plan["changed"])} changed, '
                         f'{len(plan["deleted"])} deleted files.')
            try:
                oid = remote.commit(snapshot.files, plan, message)
            except Exception as err:
                raise CommitFailed(repr(err)[:300]) from err
            if oid:
                covers.remote_paths = remote.paths('covers/')
            elif dry_run:
                covers.remote_paths |= set(cover_files)
            if output_dir:
                shutil.rmtree(output_dir, ignore_errors=True)
                shutil.copytree(tree, output_dir)
            state.update(dirty=False, last_deploy=time.time(), snapshot=snapshot, batch=0)

        # entries sampled longer ago than --entry-refresh-days are read again (scores, ranks and episode lists move),
        # oldest first, at most --max-entry-refresh per run
        aged: List[int] = []
        if entry_refresh_days > 0:
            held = set(referencing) & set(store.anime)
            aged = sorted((i for i in held if store.anime[i].get('raw_json') is None
                           or _age_days(store.anime[i]['fetched_at']) >= entry_refresh_days),
                          key=lambda i: store.anime[i]['fetched_at'] or '')[:max_entry_refresh]
        todo = missing + [i for i in aged if i not in missing]
        if aged:
            logging.info(f'{len(aged):,} entries were sampled more than {entry_refresh_days:g} days ago.')
        errors = commit_failures = 0
        stop = False
        pending = iter(todo)
        inflight: Dict = {}

        def refill(pool):
            while not stop and len(inflight) < workers * 3:
                mal_id = next(pending, None)
                if mal_id is None:
                    return
                inflight[pool.submit(fetch, mal_id)] = mal_id

        try:
            with ThreadPoolExecutor(workers) as pool:
                refill(pool)
                while inflight:
                    done, _ = wait(list(inflight), timeout=30, return_when=FIRST_COMPLETED)
                    for future in done:
                        mal_id = inflight.pop(future)
                        try:
                            take(mal_id, future.result())
                        except Exception as err:  # one entry failing must not stop the run; it is retried next time
                            errors += 1
                            COUNTERS.bump('entry_errors')
                            logging.error(f'MAL {mal_id} failed: {err!r}')
                    if max_time_limit is not None and time.time() - started >= max_time_limit and not stop:
                        stop = True
                        logging.info('Time limit reached, stop scheduling; the rest waits for the next run.')
                    if state['dirty'] and time.time() - state['last_deploy'] >= deploy_span:
                        try:
                            deploy('interval')
                            commit_failures = 0
                        except CommitFailed as err:
                            commit_failures += 1
                            state['last_deploy'] = time.time()
                            logging.error(f'Commit failed ({commit_failures} in a row), will retry: {err}')
                            if commit_failures >= max_commit_failures and not stop:
                                stop, failed = True, True
                                logging.error('The hub keeps refusing commits, stop scheduling.')
                    refill(pool)
            settle_all()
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
        for row in store.movies.values():
            by_status[row['status']] = by_status.get(row['status'], 0) + 1
        unsettled: Set[int] = {i for i in wanted if i not in store.movies and ledger[i]['reason'] != 'not_anime'}
        logging.info(f'Done in {(time.time() - started) / 60:.1f} min: {len(store.movies):,} of {len(ledger):,} '
                     f'movies recorded {by_status}, {discarded} discarded as live action, '
                     f'{len(unsettled)} waiting for an entry, {errors} entry errors, counters {COUNTERS.snapshot()}.')
    if failed:
        sys.exit(1)


@click.command()
@click.option('-r', '--repository', type=str, envvar='MOVIES_MALMATCH_REPOSITORY', default=DEFAULT_REPOSITORY,
              show_default=True, help='Dataset repository to publish to.')
@click.option('--source-repository', type=str, default=DEFAULT_SOURCE, show_default=True,
              help='The movies index to read the verdicts from.')
@click.option('--source-revision', type=str, default=None, help='Read the index at this commit (default: its head).')
@click.option('-w', '--workers', type=int, default=8, show_default=True, help='MyAnimeList entries fetched at once.')
@click.option('-s', '--deploy-span', type=duration_type(), default='5m', show_default=True,
              help='Minimum interval between two commits while results keep arriving.')
@click.option('-t', '--max-time-limit', type=duration_type(), default='3h', show_default=True,
              help='Stop fetching entries after this long.')
@click.option('--entry-refresh-days', type=float, default=30.0, show_default=True,
              help='Fetch a MAL entry again when it was sampled longer ago than this (0 turns it off).')
@click.option('--max-entry-refresh', type=int, default=1000, show_default=True,
              help='At most this many entries fetched again for their age in one run.')
@click.option('-i', '--movie-id', 'only', type=int, multiple=True, help='Handle only these Fancaps movie ids.')
@click.option('--ledger-file', type=str, default=None,
              help='Read the verdicts from this meta.json of the index instead of the hub (smoke runs).')
@click.option('--public/--private', default=False, help='Visibility of the repository when it is created.')
@click.option('--check-revision', 'check_revision_id', type=str, default=None,
              help='Audit this commit of the repository (a hash, or main); matches nothing.')
@click.option('--refresh-pages', is_flag=True, default=False,
              help='Rewrite every page from the tables even when nothing else needs doing.')
@click.option('--dry-run', is_flag=True, default=False, help='Build and audit everything, upload nothing.')
@click.option('--output-dir', type=str, default=None, help='Copy the files of the last commit here.')
def cli(repository, source_repository, source_revision, workers, deploy_span, max_time_limit, entry_refresh_days,
        max_entry_refresh, only, ledger_file, public, check_revision_id, refresh_pages, dry_run, output_dir):
    logging.try_init_root(logging.INFO)
    if check_revision_id:
        sys.exit(0 if check_revision(repository, check_revision_id) else 1)
    sync(repository=repository, source_repository=source_repository, source_revision=source_revision,
         workers=workers, deploy_span=deploy_span, max_time_limit=max_time_limit,
         entry_refresh_days=entry_refresh_days, max_entry_refresh=max_entry_refresh, only=list(only) or None,
         ledger_file=ledger_file, dry_run=dry_run, output_dir=output_dir, private=not public,
         refresh_pages=refresh_pages)


if __name__ == '__main__':
    cli()
