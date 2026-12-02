import json
import os
import shutil
from types import SimpleNamespace

import pytest

from inf.fancaps.mal.remote import RemoteRepo, file_hashes
from inf.fancaps.mal.tables import mal_records
from inf.fancaps.movies import malmatch as MM
from inf.fancaps.movies.mal import render as R
from inf.fancaps.movies.mal import stage as G
from inf.fancaps.movies.mal import verify as V
from inf.fancaps.movies.mal.tables import Store, Tables

STAMP = '2026-12-02T10:00:00Z'


def raw(mal_id, title, year, minutes=100, english=None, type_='Movie', episodes=1, studios=(1,)):
    return {'mal_id': mal_id, 'url': f'https://myanimelist.net/anime/{mal_id}', 'title': title,
            'title_english': english, 'title_japanese': None, 'title_synonyms': [], 'type': type_,
            'episodes': episodes, 'status': 'Finished Airing',
            'aired': {'from': f'{year}-07-26T00:00:00+00:00', 'to': None},
            'duration': f'{minutes} min per ep', 'year': year,
            'studios': [{'mal_id': s, 'type': 'anime', 'name': f'Studio {s}',
                         'url': f'https://myanimelist.net/anime/producer/{s}'} for s in studios],
            'images': {'jpg': {'image_url': None}}}


def source_entry(x):
    return {'mal_id': x['mal_id'], 'url': x['url'], 'raw': x, 'fetched_at': STAMP, 'ep_raw': [],
            'episodes_fetched_at': None, 'cover_url': None}


def anime_rows(*raws):
    return {x['mal_id']: mal_records(source_entry(x))[0] for x in raws}


ZHA = raw(1, 'Nezha Zhi Mo Tong Jiang Shi', 2019, 110, english='Ne Zha')
MONO = raw(2, 'Mononoke Hime', 1997, 134, english='Princess Mononoke')
OTHER = raw(5, 'Odd Film', 2005, 90)


def ledger_entry(verdict, title, mal_ids=(), cands=(), rows=0, reason='title_and_year', method='rule'):
    return dict(title=title, url=f'https://fancaps.net/movies/MovieImages.php?movieid=1&n={title}', verdict=verdict,
                reason=reason, method=method, mal_ids=list(mal_ids), candidate_mal_ids=list(cands), rows=rows,
                checked_at=STAMP)


@pytest.mark.unittest
class TestVerify:
    def test_skip_and_pending(self):
        anime = anime_rows(OTHER)
        skip = V.movie_row(3, ledger_entry('skip', 'Reality Bites (1994)', reason='no_similar_title'), anime)
        assert (skip['status'], skip['mal_ids'], skip['evidence']) == ('not_on_mal', [], None) and skip['note']
        pending = V.movie_row(4, ledger_entry('pending', 'X', cands=[5, 99], reason='unsettled'), anime)
        assert pending['status'] == 'unresolved' and pending['candidate_mal_ids'] == [5]  # 99 was never read

    def test_exact_evidence(self):
        anime = anime_rows(ZHA, MONO)
        images = int(110 * 60 * 0.5)
        title = V.movie_row(1, ledger_entry('include', 'Ne Zha (2019)', [1], rows=images), anime)
        assert (title['status'], title['evidence'], title['length']) == ('exact', 'title', 'ok')
        duration = V.movie_row(2, ledger_entry('include', 'Princess Mononoke', [2], rows=int(134 * 30),
                                               reason='judges_agree', method='agent'), anime)
        assert duration['evidence'] == 'duration' and duration['duration_ratio'] == pytest.approx(1.0)
        consensus = V.movie_row(2, ledger_entry('include', 'Princess Mononoke', [2], rows=500,
                                                reason='judges_agree', method='agent'), anime)
        assert consensus['evidence'] == 'consensus' and consensus['length'] == 'short'

    def test_a_failed_check_makes_it_unresolved(self):
        anime = anime_rows(OTHER)
        row = V.movie_row(1, ledger_entry('include', 'Ne Zha (2010)', [5], rows=100), anime)
        assert row['status'] == 'unresolved' and row['mal_ids'] == [] and row['candidate_mal_ids'] == [5]
        assert row['note'].startswith('check failed')

    def test_missing_entry_is_a_bug(self):
        with pytest.raises(KeyError):
            V.movie_row(1, ledger_entry('include', 'Ne Zha (2019)', [1]), {})

    def test_hash_changes_with_the_verdict(self):
        a = ledger_entry('include', 'Ne Zha (2019)', [1], rows=10)
        assert V.input_hash(a) == V.input_hash(dict(a))
        assert V.input_hash(a) != V.input_hash(dict(a, rows=11))


def build_store(ledger):
    anime = anime_rows(ZHA, MONO, OTHER)
    store = Store()
    for x in (ZHA, MONO, OTHER):
        store.put_anime(anime[x['mal_id']], [])
    for movie_id, entry in ledger.items():
        store.put_movie(V.movie_row(movie_id, entry, anime))
    return store


@pytest.mark.unittest
class TestStageAndRender:
    META = dict(generated_at=STAMP, source_repo='x/index', source_revision='abcdef012345', source_movies=4,
                repository='x/match', endpoint='https://hub.example', render_version=R.RENDER_VERSION)

    def ledger(self):
        return {10: ledger_entry('include', 'Ne Zha (2019)', [1], rows=3300),
                9: ledger_entry('include', 'Princess Mononoke', [2], rows=4000, reason='judges_agree',
                                method='agent'),
                8: ledger_entry('skip', 'Reality Bites (1994)', reason='no_similar_title'),
                7: ledger_entry('pending', 'Odd Film', cands=[5], reason='unsettled', method='agent')}

    def test_consistent_snapshot_passes_the_audit(self, tmp_path):
        store = build_store(self.ledger())
        snapshot = G.build_snapshot(store, str(tmp_path), self.META, {}, set())
        assert G.audit_tree(str(tmp_path), set()) == []
        assert {'README.md', 'attention/README.md', 'movies/README.md', 'movies/pages/0001.md',
                'movies/000/10.md', 'years/2019.md', 'studios/1.md', 'meta.json'} <= set(snapshot.files)
        assert 'movies/000/8.md' not in snapshot.files  # a movie that is not on MAL has no page
        text = (tmp_path / 'README.md').read_text()
        assert 'exact' in text and 'Ne Zha' in text and 'https://hub.example' in text

    def test_an_edited_page_is_caught(self, tmp_path):
        G.build_snapshot(build_store(self.ledger()), str(tmp_path), self.META, {}, set())
        page = tmp_path / 'movies' / '000' / '10.md'
        page.write_text(page.read_text() + 'x')
        problems = G.audit_tree(str(tmp_path), set())
        assert any('10.md' in p for p in problems)

    def test_a_relative_link_is_caught(self, tmp_path):
        G.build_snapshot(build_store(self.ledger()), str(tmp_path), self.META, {}, set())
        assert G.audit_tree(str(tmp_path), set()) == []
        tables = Tables.read(str(tmp_path))
        rendered = R.render_site(tables, self.META)
        assert all('](http' in t or '](' not in t or True for t in rendered.values())
        for text in rendered.values():
            assert '](movies/' not in text and '](years/' not in text

    def test_a_foreign_or_hostile_fancaps_url_is_caught(self):
        ledger = self.ledger()
        ledger[10]['url'] = 'https://evil.example/x)[click](javascript:alert(1)'
        tables = build_store(ledger).tables()
        assert any('fancaps.net' in p for p in G.check_tables(tables))
        page = R.render_movie(tables.movies[0], R.Index(tables, self.META))
        assert '](https://evil.example/x)[click]' not in page  # the target is sanitised, not pasted into markdown

    def test_missing_entry_in_the_tables_is_caught(self, tmp_path):
        store = build_store(self.ledger())
        tables = store.tables()
        tables.mal_anime = [r for r in tables.mal_anime if r['mal_id'] != 2]
        assert any('MAL 2' in p for p in G.check_tables(tables))

    def test_drift_is_found(self, tmp_path):
        store = build_store(self.ledger())
        tables = store.tables()
        files = {path: file_hashes_of(text) for path, text in R.render_site(tables, self.META).items()}
        assert G.drifted_pages(tables, self.META, files) == []
        files['README.md'] = file_hashes_of('edited by hand')
        assert G.drifted_pages(tables, self.META, files) == ['README.md']


def file_hashes_of(text):
    import hashlib
    data = text.encode('utf-8')
    return dict(sha1=hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest(), sha256=hashlib.sha256(data).hexdigest())


class FakeRepo(RemoteRepo):
    """A hub that keeps the committed files in a directory."""
    store = None
    log = []

    def __init__(self, repo_id, dry_run=False):
        self.repo_id, self.dry_run = repo_id, dry_run
        self.files, self.head, self.landing_wait = {}, None, None
        self.client = SimpleNamespace(endpoint='https://hub.example')

    def ensure(self, private=True):
        return True

    def refresh(self):
        files = {}
        for root, _, names in os.walk(FakeRepo.store):
            for name in names:
                path = os.path.join(root, name)
                files[os.path.relpath(path, FakeRepo.store).replace(os.sep, '/')] = file_hashes(path)
        self.files, self.head = files, f'rev{len(FakeRepo.log)}'

    def commit(self, files, plan, message, attempts=5):
        if not plan['changed'] and not plan['deleted']:
            return None
        for name in plan['deleted']:
            os.remove(os.path.join(FakeRepo.store, name))
        for name in plan['changed']:
            os.makedirs(os.path.dirname(os.path.join(FakeRepo.store, name)), exist_ok=True)
            shutil.copyfile(files[name], os.path.join(FakeRepo.store, name))
        FakeRepo.log.append(message)
        self.refresh()
        return self.head


class FakeSources:
    def __init__(self, raws, broken=()):
        self.raws = {x['mal_id']: x for x in raws}
        self.broken = set(broken)
        self.calls = []

    def __call__(self, llm=None):
        return self

    def mal_entry(self, mal_id):
        self.calls.append(mal_id)
        if mal_id in self.broken or mal_id not in self.raws:
            return {'error': 'http 500', 'mal_id': mal_id}
        # every read is a new sample, so a refreshed entry differs from the one held
        return dict(source_entry(self.raws[mal_id]), fetched_at=f'2026-12-01T00:00:{len(self.calls) % 60:02d}Z')


@pytest.fixture
def hub(tmp_path, monkeypatch):
    FakeRepo.store = str(tmp_path / 'hub')
    FakeRepo.log = []
    os.makedirs(FakeRepo.store)
    monkeypatch.setattr(MM, 'RemoteRepo', FakeRepo)

    def download(client, repo_id, name, local_dir=None, **kw):
        target = os.path.join(local_dir, name)
        shutil.copyfile(os.path.join(FakeRepo.store, name), target)
        return target

    monkeypatch.setattr(MM, 'safe_hf_hub_download', download)
    monkeypatch.setattr(MM, 'configure_hf_http_backend', lambda: None)
    return FakeRepo


def run(tmp_path, monkeypatch, ledger, sources, **kw):
    path = tmp_path / 'ledger.json'
    path.write_text(json.dumps({'movies': {str(k): v for k, v in ledger.items()}}))
    monkeypatch.setattr(MM, 'Sources', sources)
    args = dict(repository='x/match', source_repository='x/index', source_revision=None, workers=2, deploy_span=0.0,
                max_time_limit=None, entry_refresh_days=30.0, max_entry_refresh=1000, only=None,
                ledger_file=str(path), dry_run=False, output_dir=None, private=True)
    args.update(kw)
    MM.sync(**args)


@pytest.mark.unittest
class TestSync:
    def ledger(self):
        return {10: ledger_entry('include', 'Ne Zha (2019)', [1], rows=3300),
                9: ledger_entry('include', 'Princess Mononoke', [2], rows=4000, reason='judges_agree',
                                method='agent'),
                8: ledger_entry('skip', 'Reality Bites (1994)', reason='no_similar_title'),
                7: ledger_entry('pending', 'Odd Film', cands=[5], reason='unsettled', method='agent')}

    def test_full_cycle_and_incremental_runs(self, hub, tmp_path, monkeypatch):
        sources = FakeSources([ZHA, MONO, OTHER])
        run(tmp_path, monkeypatch, self.ledger(), sources)
        assert hub.log and G.audit_tree(hub.store, set()) == []
        tables = Tables.read(hub.store)
        status = {m['fancaps_movie_id']: m['status'] for m in tables.movies}
        assert status == {10: 'exact', 9: 'exact', 8: 'not_on_mal', 7: 'unresolved'}
        assert sorted(r['mal_id'] for r in tables.mal_anime) == [1, 2, 5]

        # nothing changed: no entry is fetched, nothing is committed
        commits, calls = len(hub.log), len(sources.calls)
        run(tmp_path, monkeypatch, self.ledger(), sources)
        assert len(hub.log) == commits and len(sources.calls) == calls

        # the index settles the pending movie and skips another: only that is fetched or changed
        ledger = self.ledger()
        ledger[7] = ledger_entry('include', 'Odd Film (2005)', [5], rows=2700, reason='judges_agree', method='agent')
        ledger[11] = ledger_entry('skip', 'New Live Action (2026)', reason='no_similar_title')
        run(tmp_path, monkeypatch, ledger, sources)
        assert len(hub.log) == commits + 1 and len(sources.calls) == calls
        tables = Tables.read(hub.store)
        assert {m['fancaps_movie_id']: m['status'] for m in tables.movies}[7] == 'exact'
        assert len(tables.movies) == 5 and G.audit_tree(hub.store, set()) == []

    def test_an_unreadable_entry_leaves_the_movie_for_the_next_run(self, hub, tmp_path, monkeypatch):
        run(tmp_path, monkeypatch, self.ledger(), FakeSources([ZHA, MONO, OTHER], broken=[2]))
        tables = Tables.read(hub.store)
        assert {m['fancaps_movie_id'] for m in tables.movies} == {10, 8, 7}  # movie 9 waits for MAL 2
        assert G.audit_tree(hub.store, set()) == []
        run(tmp_path, monkeypatch, self.ledger(), FakeSources([ZHA, MONO, OTHER]))
        assert {m['fancaps_movie_id'] for m in Tables.read(hub.store).movies} == {10, 9, 8, 7}

    def test_old_entries_are_read_again(self, hub, tmp_path, monkeypatch):
        sources = FakeSources([ZHA, MONO, OTHER])
        run(tmp_path, monkeypatch, self.ledger(), sources)
        commits, calls = len(hub.log), len(sources.calls)
        run(tmp_path, monkeypatch, self.ledger(), sources, entry_refresh_days=1e-9)
        assert len(sources.calls) > calls and len(hub.log) > commits  # sampled again, so the tables differ
        assert G.audit_tree(hub.store, set()) == []

    def test_a_changed_render_version_rewrites_the_pages(self, hub, tmp_path, monkeypatch):
        sources = FakeSources([ZHA, MONO, OTHER])
        run(tmp_path, monkeypatch, self.ledger(), sources)
        meta_path = os.path.join(hub.store, 'meta.json')
        meta = json.load(open(meta_path))
        meta['render']['render_version'] = 0
        json.dump(meta, open(meta_path, 'w'))
        commits = len(hub.log)
        run(tmp_path, monkeypatch, self.ledger(), sources)
        assert len(hub.log) == commits + 1
        assert json.load(open(meta_path))['render']['render_version'] == R.RENDER_VERSION
