"""Index the movies section of Fancaps, published as ``deepghs/fancaps_anime_movies_index``.

The section is mostly live action, so nothing is read blindly. Each run

1. lists the movies of the site (27 light requests);
2. decides, for every movie that is new, renamed or whose verdict is due, whether MyAnimeList has an entry for
   it (:mod:`.judge`); the verdict, the reason and the MyAnimeList ids go into the ledger in ``meta.json``;
3. reads the screenshots of every movie that was taken in, and looks again at the galleries of the ones
   already in the table (one request each) to read again those that changed.

Every commit is consistent on its own and is a place to resume from: the ledger, the table and the files
derived from them are staged from one in-memory state and audited from the staged files before they are
sent (:mod:`.stage`); a movie enters the table only after every page of it was read and added up; a verdict
is never decided twice for nothing, because it is in the ledger, with the day it was made. A run with nothing
to do commits nothing. See :mod:`.ledger` for when a verdict is looked at again.

Configuration is read from the environment, as for the anime matching (see :mod:`inf.fancaps.malmatch`)::

    MALMATCH_LLM_BASE_URL, MALMATCH_LLM_API_KEY, MALMATCH_LLM_MODELS (two models),
    MALMATCH_SEARCH_URL, MALMATCH_SEARCH_API_KEY (optional), HF_ENDPOINT, HF_TOKEN
"""
import datetime
import json
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Dict, List, NamedTuple, Optional

import click
import pyarrow as pa
from ditk import logging
from hbutils.string import plural_word
from hbutils.system import TemporaryDirectory
from huggingface_hub.utils import EntryNotFoundError

from inf.fancaps.client import SiteBlocked, SiteError, SiteGone
from inf.fancaps.mal.config import load_llm_config
from inf.fancaps.mal.llm import LlmClient
from inf.fancaps.mal.net import COUNTERS
from inf.fancaps.mal.remote import RemoteRepo
from inf.fancaps.mal.sources import Sources
from inf.utils.duration import duration_type
from inf.utils.safe import configure_hf_http_backend, safe_hf_hub_download
from .judge import decide, duration_ratio, movie_year
from .ledger import OLD_RULE, PIPELINE_VERSION, age_days, input_hash, now, probe_due, recheck_reason, summarize
from .review import applied, ledger_fields, load_reviews, review_for
from .site import Movie, MovieClient, movie_fetcher
from .stage import FORMAT_VERSION, audit_tree, build_tree
from .table import empty_table, movie_rows, read_table, replace_movies

DEFAULT_REPOSITORY = 'deepghs/fancaps_anime_movies_index'
#: The listing of a run is refused when it holds fewer than this share of the movies already known.
MIN_LISTING_SHARE = 0.8


class AuditFailed(RuntimeError):
    """A staged commit is not consistent with itself; it was not sent."""


class CommitFailed(RuntimeError):
    """The hub did not take a commit. Nothing is lost: the results stay in memory for the next attempt."""


class Outcome(NamedTuple):
    movie: Movie
    entry: dict
    #: Rows to put in the table in place of the ones the movie has (None: leave the table alone).
    rows: Optional[pa.Table]
    #: Whether the movie's current rows must go (it is no longer taken in, or it is read again).
    drop: bool


def ratio_for(sources: Sources, ids: List[int], images: int) -> Optional[float]:
    if len(ids) != 1:
        return None
    entry = sources.mal_entry(ids[0])
    return None if 'error' in entry else duration_ratio(images, entry)


REVIEW_DUE = 'reviewed by hand'
REVIEW_RECHECK = 'reviewed not on MAL, asked again'


def process_movie(client: MovieClient, sources: Sources, llm: Optional[LlmClient], movie: Movie,
                  prev: Optional[dict], reason: Optional[str], now_stamp: str,
                  decider: Callable = decide, review: Optional[dict] = None) -> Outcome:
    """Decide the movie when ``reason`` says it is due, read its gallery when it is taken in and needs it.

    A movie reviewed by hand (``review``, see :mod:`.review`) takes the reviewed verdict instead of asking the
    judges; a reviewed "not on MAL" is asked again after a long interval, and only an agreeing match replaces it.

    Raises :class:`SiteError` or ``RuntimeError`` when something outside could not be read; the caller then
    leaves the ledger as it was, so the next run tries the movie again.
    """
    entry = dict(prev or {})
    entry.update(title=movie.title, url=movie.url)
    h = input_hash(movie.title)
    counted = {}

    def count_images() -> int:
        counted['count'] = client.count(movie.url)
        return counted['count'].images

    if reason == REVIEW_DUE and review is not None:
        entry.update(ledger_fields(review), input_hash=h, pipeline_version=PIPELINE_VERSION, checked_at=now_stamp,
                     ratio=None)
        entry.pop('note', None)
        entry.pop('overrides_review', None)
        if entry['verdict'] != 'include':
            entry.setdefault('rows', 0)
            return Outcome(movie, entry, None, bool(prev and prev.get('rows')))
        reason = None  # taken in: go on to read the gallery below (unless it is already in the table)
    elif reason == REVIEW_RECHECK and review is not None:
        result = decider(sources, llm, movie.title, count_images, None)
        if result['verdict'] != 'include':
            entry.update(checked_at=now_stamp)  # the review stands; asked again after the next interval
            return Outcome(movie, entry, None, False)
        # MyAnimeList added the film since the review: the agreeing judges win, and the review is not applied again
        entry.update(verdict='include', reason=result['reason'], method=result['method'], mal_ids=result['mal_ids'],
                     candidate_mal_ids=result['candidate_mal_ids'], checked_at=now_stamp, ratio=result['ratio'],
                     tools=result['tools'], overrides_review=review['reviewed_at'])
        reason = None
    if reason is not None:
        # a skip of a recent movie that comes due again stands while the evidence is the same; every other
        # reason (a pending or an old verdict, a rename, a new pipeline) is decided from scratch
        reuse = prev if reason and reason.startswith('skip verdict of a recent') else None
        result = decider(sources, llm, movie.title, count_images, reuse)
        verdict = result['verdict']
        # a movie the old rule took in has to be confirmed now: an unsettled answer leaves it open for review
        if prev and prev.get('verdict') == 'include' and verdict == 'pending' and reason != OLD_RULE:
            # an indecisive recheck must not undo a verdict that was settled; look again after the next interval
            entry.update(checked_at=now_stamp, note=f'recheck was not settled: {result["reason"]}'[:200])
            return Outcome(movie, entry, None, False)
        entry.update(
            verdict=verdict, reason=result['reason'], method=result['method'], mal_ids=result['mal_ids'],
            candidate_mal_ids=result['candidate_mal_ids'], input_hash=h, pipeline_version=PIPELINE_VERSION,
            checked_at=now_stamp, ratio=result['ratio'], tools=result['tools'])
        entry.pop('note', None)
        if 'count' in counted:
            entry.update(pages=counted['count'].pages, last=counted['count'].last, probed_at=now_stamp)
        if verdict != 'include':
            entry.setdefault('rows', 0)
            return Outcome(movie, entry, None, bool(prev and prev.get('rows')))
    # taken in: read the gallery when it was never read, or when the last page says it changed
    count = counted.get('count') or client.count(movie.url)
    # a movie that was renamed carries its old name in every row, so it is read again as well
    unchanged = bool(prev and prev.get('rows') and (prev.get('pages'), prev.get('last')) == (count.pages, count.last)
                     and (prev.get('title'), prev.get('url')) == (movie.title, movie.url))
    entry.update(probed_at=now_stamp)
    if unchanged:
        if entry.get('method') == 'reviewed' and entry.get('ratio') is None:
            entry['ratio'] = ratio_for(sources, entry['mal_ids'], prev['rows'])
        return Outcome(movie, entry, None, False)
    crawled = client.crawl(movie.url)
    entry.update(pages=crawled.count.pages, last=crawled.count.last)
    ratio = ratio_for(sources, entry['mal_ids'], len(crawled.images))
    if ratio is not None or len(entry['mal_ids']) == 1:
        entry['ratio'] = ratio
    return Outcome(movie, entry, movie_rows(movie, crawled.images), True)


def plan_work(listing: Dict[int, Movie], ledger: Dict[str, dict], this_year: int, recheck_days: float,
              full_recheck_days: float, probe_days: float, only: Optional[List[int]] = None,
              reviews: Optional[Dict[int, dict]] = None):
    """``[(movie, reason or None)]`` newest first; ``reason`` None means only the gallery is looked at."""
    todo = []
    for movie in sorted(listing.values(), key=lambda m: m.id, reverse=True):
        if only and movie.id not in only:
            continue
        prev = ledger.get(str(movie.id))
        review = review_for(reviews or {}, movie.id, movie.title)
        if review is not None:
            # a reviewed verdict is not decided again by the judges, except a "not on MAL" after a long interval
            if prev and prev.get('overrides_review') == review['reviewed_at']:
                pass  # MyAnimeList added the film after the review; it is handled like any judged movie
            elif not applied(prev, review):
                todo.append((movie, REVIEW_DUE))
                continue
            else:
                age = age_days(prev.get('checked_at'))
                if review['verdict'] == 'not_on_mal' and (age is None or age >= full_recheck_days):
                    todo.append((movie, REVIEW_RECHECK))
                elif probe_due(prev, probe_days):
                    todo.append((movie, None))
                continue
        reason = 'requested' if only else recheck_reason(
            prev, input_hash(movie.title), movie_year(movie.title), this_year, recheck_days, full_recheck_days)
        if reason:
            todo.append((movie, reason))
        elif prev and probe_due(prev, probe_days):
            todo.append((movie, None))
    return todo


def list_with_retries(client: MovieClient, attempts: int = 6, wait: float = 60.0) -> Dict[int, Movie]:
    """The site's movie list; a listing page the site answers with a server error is tried again later."""
    for attempt in range(1, attempts + 1):
        try:
            return client.movie_list()
        except SiteBlocked:
            raise
        except SiteError as err:
            if attempt == attempts:
                raise
            logging.warning(f'Listing failed ({attempt}/{attempts}): {err}; trying again in {wait:.0f}s')
            time.sleep(wait * attempt)


def load_remote(repo: RemoteRepo, work: str):
    """``(ledger, table, listing stamp, format version)`` of the head commit; empty when the repository has none yet."""
    if 'meta.json' not in repo.files:
        return {}, empty_table(), None, None
    meta_path = safe_hf_hub_download(repo.client, repo.repo_id, 'meta.json', repo_type='dataset',
                                     revision=repo.head, local_dir=work)
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    table = empty_table()
    if 'movies.parquet' in repo.files:
        try:
            path = safe_hf_hub_download(repo.client, repo.repo_id, 'movies.parquet', repo_type='dataset',
                                        revision=repo.head, local_dir=work)
            table = read_table(path)
        except EntryNotFoundError:
            pass
    return meta['movies'], table, (meta.get('listing') or {}).get('checked_at'), meta.get('format_version')


def sync(repository: str, max_time_limit: Optional[float] = 5 * 3600, deploy_span: float = 600.0, workers: int = 12,
         recheck_days: float = 6.5, full_recheck_days: float = 90.0, probe_days: float = 7.0,
         max_movies: Optional[int] = None, only: Optional[List[int]] = None, proxy: Optional[str] = None,
         dry_run: bool = False, output_dir: Optional[str] = None, client: Optional[MovieClient] = None,
         sources: Optional[Sources] = None, llm: Optional[LlmClient] = None, decider: Callable = decide,
         reviews: Optional[Dict[int, dict]] = None):
    """
    One run: list the movies, decide the due ones, read what was taken in, commit.

    :param repository: Index dataset repository.
    :param max_time_limit: Stop scheduling movies after this many seconds. ``None`` is unlimited.
    :param deploy_span: Minimum seconds between two commits while results keep arriving.
    :param workers: Movies handled at the same time.
    :param recheck_days: Unsettled and recent skip verdicts are decided again when older than this.
    :param full_recheck_days: Any verdict is decided again when older than this.
    :param probe_days: The gallery of a movie in the table is looked at again when last looked at before this.
    :param max_movies: Stop after scheduling this many movies (smoke runs).
    :param only: Handle only these Fancaps movie ids.
    :param proxy: Optional proxy url for Fancaps.
    :param dry_run: Build and audit everything, upload nothing.
    :param output_dir: With ``dry_run``, where the files of the last commit are copied.
    """
    start = time.time()
    deadline = start + max_time_limit if max_time_limit else None
    configure_hf_http_backend()
    repo = RemoteRepo(repository, dry_run=dry_run)
    if repo.ensure():
        repo.refresh()
    client = client or MovieClient(movie_fetcher(proxy))
    if llm is None and sources is None:
        config = load_llm_config()
        llm, sources = LlmClient(config), Sources(config)
    sources = sources or Sources(None)
    this_year = datetime.datetime.now(datetime.timezone.utc).year

    with TemporaryDirectory() as work:
        ledger, table, published_stamp, published_format = load_remote(repo, work)
        logging.info(f'Ledger loaded: {plural_word(len(ledger), "movie")}, {plural_word(table.num_rows, "image")} '
                     f'in the table.')
        client.ensure_access()
        listing = list_with_retries(client)
        if ledger and len(listing) < MIN_LISTING_SHARE * len(ledger):
            raise SiteError(f'The site lists {len(listing)} movies but {len(ledger)} are known; refusing to go on '
                            f'with what looks like a partial listing.')
        logging.info(f'The site lists {plural_word(len(listing), "movie")}.')
        published = json.dumps({k: {f: v for f, v in e.items() if f != 'probed_at'} for k, e in ledger.items()},
                               sort_keys=True)
        if ledger and published_format != FORMAT_VERSION:
            published = None  # the files of the head commit were written by another layout: write them all again
            logging.info(f'The head commit has format {published_format}, this run writes {FORMAT_VERSION}.')
        for key, entry in ledger.items():
            if int(key) not in listing:
                entry['gone'] = True
            else:
                entry.pop('gone', None)
        reviews = load_reviews() if reviews is None else reviews
        todo = plan_work(listing, ledger, this_year, recheck_days, full_recheck_days, probe_days, only, reviews)
        decide_n = sum(1 for _, r in todo if r)
        logging.info(f'{plural_word(decide_n, "movie")} to decide, {len(todo) - decide_n} galleries to look at.')

        stamp = {'listing': published_stamp or now()}
        state = {'table': table, 'last_deploy': time.time(), 'commits': 0, 'published': published}
        fresh: List[pa.Table] = []
        drops: List[int] = []
        counters = {'decided': 0, 'included': 0, 'crawled': 0, 'failed': 0}

        def fingerprint() -> str:
            """The ledger without the probe times: a run that only looked at galleries commits nothing."""
            return json.dumps({k: {f: v for f, v in e.items() if f != 'probed_at'} for k, e in ledger.items()},
                              sort_keys=True)

        def apply(outcome: Outcome):
            ledger[str(outcome.movie.id)] = outcome.entry
            if outcome.drop or outcome.rows is not None:
                drops.append(outcome.movie.id)
            if outcome.rows is not None:
                fresh.append(outcome.rows)

        def deploy(reason: str) -> bool:
            if fingerprint() == state['published'] and not fresh and not drops:
                return True
            table = replace_movies(state['table'], fresh, drops)
            stamp['listing'] = now()  # only a changed ledger gets here, so the stamp moves with the content
            with TemporaryDirectory(dir=work) as tree:
                files = build_tree(ledger, table, tree, stamp['listing'])
                problems = audit_tree(tree)
                if problems:
                    raise AuditFailed('; '.join(problems[:5]))
                plan = repo.plan(files, [])
                if not plan['changed'] and not plan['deleted']:
                    fresh.clear(), drops.clear()
                    state.update(table=table, published=fingerprint())
                    return True
                s = summarize(ledger)
                message = (f'Update the movie ledger: {s["verdicts"]["include"]} taken in, {s["verdicts"]["skip"]} '
                           f'skipped, {s["verdicts"]["pending"]} pending, {plural_word(table.num_rows, "image")}')
                logging.info(f'COMMIT ({reason}): {message}')
                if dry_run and output_dir:
                    shutil.rmtree(output_dir, ignore_errors=True)
                    shutil.copytree(tree, output_dir)
                try:
                    started = time.time()
                    repo.commit(files, plan, message)
                    logging.info(f'Commit took {time.time() - started:.0f}s.')
                except Exception as err:
                    raise CommitFailed(repr(err)[:300]) from err
                state['commits'] += 1
                fresh.clear(), drops.clear()
                state.update(table=table, published=fingerprint(), last_deploy=time.time())
            return True

        todo_iter = iter(todo)
        scheduled, finished, last_log = 0, 0, time.time()
        inflight: Dict[object, tuple] = {}
        failures = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while True:
                    while (len(inflight) < workers * 2 and (deadline is None or time.time() < deadline)
                           and (max_movies is None or scheduled < max_movies)):
                        item = next(todo_iter, None)
                        if item is None:
                            break
                        movie, reason = item
                        future = pool.submit(process_movie, client, sources, llm, movie,
                                             ledger.get(str(movie.id)), reason, now(), decider,
                                             review_for(reviews, movie.id, movie.title))
                        inflight[future] = item
                        scheduled += 1
                    if not inflight:
                        break
                    done, _ = wait(list(inflight), timeout=5.0, return_when=FIRST_COMPLETED)
                    blocked = None
                    for future in done:
                        movie, reason = inflight.pop(future)
                        finished += 1
                        try:
                            outcome = future.result()
                        except SiteBlocked as err:
                            blocked = err
                            continue
                        except (SiteError, SiteGone, RuntimeError) as err:
                            counters['failed'] += 1
                            logging.warning(f'Movie {movie.id} ({movie.title!r}) not handled: {err}')
                            continue
                        apply(outcome)
                        counters['decided'] += bool(reason)
                        counters['included'] += outcome.entry['verdict'] == 'include' and bool(reason)
                        counters['crawled'] += outcome.rows is not None
                    if blocked is not None:
                        raise blocked
                    if time.time() - last_log >= 60:
                        logging.info(f'{finished}/{len(todo)} movies handled: {counters}, '
                                     f'{client.fetcher.requests} Fancaps requests, {COUNTERS.snapshot()}')
                        last_log = time.time()
                    if time.time() - state['last_deploy'] >= deploy_span:
                        try:
                            deploy('span')
                        except CommitFailed as err:
                            failures += 1
                            state['last_deploy'] = time.time()
                            logging.warning(f'Commit failed ({failures}): {err}; the results stay in memory')
                            if failures >= 6:
                                raise
        finally:
            for attempt in range(3):
                try:
                    deploy('final')
                    break
                except CommitFailed as err:
                    logging.warning(f'Final commit failed ({attempt + 1}/3): {err}')
                    time.sleep(60)
            else:
                raise CommitFailed('the final commit did not go through')
        s = summarize(ledger)
        logging.info(f'Done: {counters}, {state["commits"]} commits, {s["verdicts"]}, '
                     f'{plural_word(s["rows"], "image")} in the table, {client.fetcher.requests} Fancaps requests '
                     f'in {time.time() - start:.0f}s, {COUNTERS.snapshot()}.')


@click.command(
    context_settings={'help_option_names': ['-h', '--help']},
    help='Index the movies section of Fancaps: decide which movies MyAnimeList knows, read the screenshots of '
         'those, and commit the table and the ledger to the index repository.',
)
@click.option('-r', '--repository', type=str, envvar='REMOTE_REPOSITORY_FC_MOVIES', default=DEFAULT_REPOSITORY,
              show_default=True, help='Index dataset repository.')
@click.option('-t', '--max-time-limit', type=duration_type(), default='5h', show_default=True,
              help='Stop scheduling movies after this long.')
@click.option('-s', '--deploy-span', type=duration_type(), default='10m', show_default=True,
              help='Minimum interval between two commits while results keep arriving.')
@click.option('-w', '--workers', type=int, default=12, show_default=True, help='Movies handled at the same time.')
@click.option('--recheck-days', type=float, default=6.5, show_default=True,
              help='Decide unsettled and recent skipped movies again when their verdict is older than this.')
@click.option('--full-recheck-days', type=float, default=90.0, show_default=True,
              help='Decide any movie again when its verdict is older than this.')
@click.option('--probe-days', type=float, default=7.0, show_default=True,
              help='Look at the gallery of a movie in the table again when it was last looked at before this.')
@click.option('-n', '--max-movies', type=int, default=None, help='Stop after this many movies (smoke runs).')
@click.option('--movie-id', 'only', type=int, multiple=True, help='Handle only this movie id (repeatable).')
@click.option('--proxy', type=str, envvar='FANCAPS_PROXY', default=None, help='Proxy url for Fancaps.')
@click.option('--dry-run', is_flag=True, default=False, help='Build and audit everything, upload nothing.')
@click.option('--output-dir', type=str, default=None, help='With --dry-run, copy the files of the last commit here.')
def cli(repository, max_time_limit, deploy_span, workers, recheck_days, full_recheck_days, probe_days, max_movies,
        only, proxy, dry_run, output_dir):
    logging.try_init_root(logging.INFO)
    sync(repository=repository, max_time_limit=max_time_limit, deploy_span=deploy_span, workers=workers,
         recheck_days=recheck_days, full_recheck_days=full_recheck_days, probe_days=probe_days,
         max_movies=max_movies, only=list(only) or None, proxy=proxy, dry_run=dry_run, output_dir=output_dir)


if __name__ == '__main__':
    cli()
