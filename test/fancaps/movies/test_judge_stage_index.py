import json
import os
import shutil
from types import SimpleNamespace

import pytest

from inf.fancaps.mal.remote import RemoteRepo
from inf.fancaps.movies import index as IDX
from inf.fancaps.movies import judge as J
from inf.fancaps.movies import ledger as L
from inf.fancaps.movies import stage as G
from inf.fancaps.movies import table as T
from inf.fancaps.movies.site import Count, Crawled, Movie


def mal(mal_id, title, year, minutes=100, episodes=1, english=None, type_='Movie'):
    return dict(mal_id=mal_id, title=title, english=english, japanese=None, synonyms=[], type=type_,
                episodes=episodes, aired_from=f'{year}-01-01', duration_sec=minutes * 60, status='Finished Airing')


class FakeSources:
    can_search = False

    def __init__(self, entries):
        self.entries = {e['mal_id']: e for e in entries}
        self.searches = []

    def mal_search(self, q, limit=8):
        self.searches.append(q)
        return [e for e in self.entries.values() if J.similarity(q, e['title']) > 0.3
                or J.similarity(q, e['english'] or '') > 0.3]

    def mal_entry(self, mal_id):
        return self.entries.get(mal_id, {'error': 'http 404', 'mal_id': mal_id})

    def anilist_search(self, q):
        return []


class FakeLlm:
    def __init__(self, answers):
        self.models = ['m1', 'm2']
        self.answers = answers  # per model: dict answer
        self.calls = 0

    def chat(self, model, messages, tools=None, max_tokens=4000):
        self.calls += 1
        return {'choices': [{'message': {'content': json.dumps(self.answers[model])}}]}


def answer(verdict, ids=()):
    return dict(verdict=verdict, mal_ids=list(ids), confidence='high', reason='because')


def counter(images):
    calls = []

    def count():
        calls.append(1)
        return images

    count.calls = calls
    return count


ZHA = mal(1, 'Nezha Zhi Mo Tong Jiang Shi', 2019, 110, english='Ne Zha')
MONONOKE = mal(2, 'Mononoke Hime', 1997, 134, english='Princess Mononoke')


@pytest.mark.unittest
class TestJudge:
    def test_year_helpers(self):
        assert J.movie_year('Ne Zha (2019)') == 2019
        assert J.movie_year('L.O.R.D: Legend of Ravaging Dynasties (2016') == 2016
        assert J.movie_year('Tarzan') is None
        assert J.strip_year('Ne Zha (2019)') == 'Ne Zha'

    def test_relevance_gate(self):
        near = mal(5, 'Nezha Zhi Mo Tong Jiang Shi', 2019, english='Ne Zha Birth')  # similar, not identical
        assert J.relevant('Ne Zha (2019)', ZHA) and J.relevant('Ne Zha Birth (2019)', near)
        weak = mal(6, 'Princess Tutu', 2002, english='Princess')
        assert not J.relevant('Princess Mononoke (1997)', weak)  # similar-ish, wrong year
        assert J.relevant('Princess Mononoke', weak)  # no year in the title: nothing to rule it out

    def test_no_similar_title_is_skipped_without_counting(self):
        count = counter(3000)
        result = J.decide(FakeSources([ZHA]), None, 'Reality Bites (1994)', count)
        assert (result['verdict'], result['reason'], result['method']) == ('skip', 'no_similar_title', 'rule')
        assert not count.calls

    def test_rule_takes_in_exact_title_with_year(self):
        count = counter(int(110 * 60 * 0.5))
        result = J.decide(FakeSources([ZHA]), None, 'Ne Zha (2019)', count)
        assert (result['verdict'], result['mal_ids'], result['reason']) == ('include', [1], 'title_and_year')
        assert result['ratio'] == pytest.approx(1.0) and len(count.calls) == 1

    def test_rule_needs_a_year_and_a_plausible_length(self):
        sources = FakeSources([ZHA])
        assert J.rule_decide('Ne Zha', [ZHA], 3300) is None
        assert J.rule_decide('Ne Zha (2019)', [ZHA], 60) is None  # almost nothing of it on fancaps
        assert J.rule_decide('Ne Zha (2019)', [ZHA], 3300 * 5) is None
        assert J.rule_decide('Ne Zha (2022)', [ZHA], 3300) is None
        assert J.rule_decide('Ne Zha (2019)', [ZHA, dict(ZHA, mal_id=9)], 3300) is None
        assert sources.searches == []

    def test_judges_agreeing_take_the_movie_in(self):
        llm = FakeLlm({'m1': answer('match', [2]), 'm2': answer('match', [2])})
        result = J.decide(FakeSources([MONONOKE]), llm, 'Princess Mononoke', counter(4000))
        assert (result['verdict'], result['mal_ids'], result['reason'], result['method']) == (
            'include', [2], 'judges_agree', 'agent')

    def test_judges_disagreeing_leave_it_pending(self):
        llm = FakeLlm({'m1': answer('match', [2]), 'm2': answer('not_on_mal')})
        result = J.decide(FakeSources([MONONOKE]), llm, 'Princess Mononoke', counter(4000))
        assert (result['verdict'], result['reason']) == ('pending', 'judges_disagree')
        assert result['candidate_mal_ids'] == [2]

    def test_a_recent_skip_stands_while_the_evidence_is_the_same(self):
        llm = FakeLlm({'m1': answer('not_on_mal'), 'm2': answer('not_on_mal')})
        sources = FakeSources([mal(3, 'Starship Troopers', 1988, english='Starship Troopers')])
        first = J.decide(sources, llm, 'Starship Troopers', counter(5000))
        calls = llm.calls
        again = J.decide(sources, llm, 'Starship Troopers', counter(5000), previous=dict(first))
        assert again['verdict'] == 'skip' and llm.calls == calls  # nobody was asked again
        richer = FakeSources([mal(3, 'Starship Troopers', 1988, english='Starship Troopers'),
                              mal(4, 'Starship Troopers 2', 2004)])
        J.decide(richer, llm, 'Starship Troopers', counter(5000), previous=dict(first))
        assert llm.calls > calls  # a new close hit is new evidence

    def test_both_not_on_mal_skips(self):
        llm = FakeLlm({'m1': answer('not_on_mal'), 'm2': answer('not_on_mal')})
        sources = FakeSources([mal(3, 'Starship Troopers', 1988, english='Starship Troopers')])
        result = J.decide(sources, llm, 'Starship Troopers', counter(5000))
        assert (result['verdict'], result['reason']) == ('skip', 'not_on_mal')

    def test_guard_catches_a_wrong_year(self):
        llm = FakeLlm({'m1': answer('match', [1]), 'm2': answer('match', [1])})
        result = J.decide(FakeSources([ZHA]), llm, 'Ne Zha (2010)', counter(3300))
        assert result['verdict'] == 'pending' and result['reason'].startswith('guard: year 2010')

    def test_a_model_may_not_name_an_id_it_never_saw(self):
        llm = FakeLlm({'m1': answer('match', [99]), 'm2': answer('match', [99])})
        result = J.decide(FakeSources([MONONOKE]), llm, 'Princess Mononoke', counter(4000))
        assert (result['verdict'], result['reason']) == ('pending', 'unsettled')

    def test_without_models_the_hard_ones_wait(self):
        result = J.decide(FakeSources([MONONOKE]), None, 'Princess Mononoke', counter(4000))
        assert (result['verdict'], result['reason']) == ('pending', 'llm_unavailable')

    def test_mal_outage_is_an_error_not_a_verdict(self):
        class Down(FakeSources):
            def mal_search(self, q, limit=8):
                raise RuntimeError('MAL search http 503')

        with pytest.raises(RuntimeError):
            J.decide(Down([]), None, 'Anything (2020)', counter(1))


def make_ledger_and_table():
    ledger = {
        '1': dict(title='Ne Zha (2019)', url='u1', verdict='include', reason='title_and_year', method='rule',
                  mal_ids=[1], candidate_mal_ids=[], input_hash=L.input_hash('Ne Zha (2019)'),
                  pipeline_version=1, checked_at=L.now(), ratio=1.0, rows=0),
        '2': dict(title='Reality Bites (1994)', url='u2', verdict='skip', reason='no_similar_title', method='rule',
                  mal_ids=[], candidate_mal_ids=[], input_hash='x', pipeline_version=1, checked_at=L.now(),
                  rows=0)}
    movie = Movie(1, 'Ne Zha (2019)', 'u1')
    table = T.movie_rows(movie, [(10, 't10'), (11, 't11')])
    return ledger, table


@pytest.mark.unittest
class TestStage:
    def test_consistent_tree_passes(self, tmp_path):
        ledger, table = make_ledger_and_table()
        files = G.build_tree(ledger, table, str(tmp_path), '2026-12-02T00:00:00Z')
        assert set(files) == set(G.FILES) | set(G.FIGURE_NAMES)
        assert G.audit_tree(str(tmp_path)) == []
        assert ledger['1']['rows'] == 2
        assert json.load(open(tmp_path / 'movies.json'))[0]['images'] == 2

    @pytest.mark.parametrize('victim,damage', [
        ('movies.json', lambda t: t.write_text('[]')),
        ('README.md', lambda t: t.write_text(t.read_text() + 'x')),
    ])
    def test_edited_derived_file_is_caught(self, tmp_path, victim, damage):
        ledger, table = make_ledger_and_table()
        G.build_tree(ledger, table, str(tmp_path), 's')
        damage(tmp_path / victim)
        assert any(victim in p for p in G.audit_tree(str(tmp_path)))

    def test_ledger_rows_that_do_not_match_the_table(self, tmp_path):
        ledger, table = make_ledger_and_table()
        G.build_tree(ledger, table, str(tmp_path), 's')
        meta = json.load(open(tmp_path / 'meta.json'))
        meta['movies']['1']['rows'] = 5
        json.dump(meta, open(tmp_path / 'meta.json', 'w'))
        problems = G.audit_tree(str(tmp_path))
        assert problems  # the hash of meta.json is not in meta.json, so the row counts are what gives it away

    def test_include_without_mal_ids_is_caught(self, tmp_path):
        ledger, table = make_ledger_and_table()
        ledger['1']['mal_ids'] = []
        G.build_tree(ledger, table, str(tmp_path), 's')
        assert any('mal_ids' in p for p in G.audit_tree(str(tmp_path)))


class FakeClient:
    def __init__(self, movies, galleries):
        self.movies = movies
        self.galleries = galleries  # url -> list of image ids
        self.fetcher = SimpleNamespace(requests=0)
        self.counts = 0
        self.crawls = 0

    def ensure_access(self):
        return 'fake'

    def movie_list(self):
        return dict(self.movies)

    def count(self, url):
        self.counts += 1
        n = len(self.galleries[url])
        return Count((n - 1) // 36 + 1, (n - 1) % 36 + 1)

    def crawl(self, url):
        self.crawls += 1
        ids = self.galleries[url]
        return Crawled([(i, f't{i}') for i in ids], self.count(url))


def decider_for(table):
    def decider(sources, llm, title, count_images, previous=None):
        verdict = table[title]
        if verdict != 'skip':
            count_images()
        if verdict == 'include':
            return dict(verdict='include', reason='title_and_year', method='rule', mal_ids=[1], candidate_mal_ids=[],
                        tools=0, images=1, ratio=1.0)
        return dict(verdict=verdict, reason='no_similar_title' if verdict == 'skip' else 'unsettled',
                    method='rule', mal_ids=[], candidate_mal_ids=[], tools=0, images=None, ratio=None)

    return decider


@pytest.mark.unittest
class TestProcess:
    MOVIE = Movie(1, 'Ne Zha (2019)', 'u1')

    def run(self, client, prev, reason, verdicts=None):
        sources = FakeSources([ZHA])
        return IDX.process_movie(client, sources, None, self.MOVIE, prev, reason, L.now(),
                                 decider_for(verdicts or {'Ne Zha (2019)': 'include'}))

    def test_new_included_movie_is_read(self):
        client = FakeClient({1: self.MOVIE}, {'u1': list(range(100, 140))})
        out = self.run(client, None, 'new')
        assert out.entry['verdict'] == 'include' and out.rows.num_rows == 40 and out.drop
        assert (out.entry['pages'], out.entry['last']) == (2, 4) and client.crawls == 1

    def test_skipped_movie_costs_no_read(self):
        client = FakeClient({1: self.MOVIE}, {'u1': [1]})
        out = self.run(client, None, 'new', {'Ne Zha (2019)': 'skip'})
        assert out.entry['verdict'] == 'skip' and out.rows is None and not out.drop and client.crawls == 0

    def test_unchanged_gallery_is_only_probed(self):
        client = FakeClient({1: self.MOVIE}, {'u1': list(range(100, 140))})
        first = self.run(client, None, 'new').entry
        first['rows'] = 40
        client.crawls = 0
        out = self.run(client, first, None)
        assert out.rows is None and not out.drop and client.crawls == 0 and client.counts >= 2

    def test_changed_gallery_is_read_again(self):
        client = FakeClient({1: self.MOVIE}, {'u1': list(range(100, 140))})
        first = self.run(client, None, 'new').entry
        first['rows'] = 40
        client.galleries['u1'] = list(range(100, 150))
        out = self.run(client, first, None)
        assert out.rows.num_rows == 50 and out.drop

    def test_renamed_movie_is_read_again_for_the_new_name(self):
        client = FakeClient({1: self.MOVIE}, {'u1': list(range(100, 140))})
        first = self.run(client, None, 'new').entry
        first.update(rows=40, title='Old name')
        out = self.run(client, first, None)
        assert out.rows is not None and out.entry['title'] == 'Ne Zha (2019)'

    def test_included_movie_turning_skip_loses_its_rows(self):
        client = FakeClient({1: self.MOVIE}, {'u1': [1, 2]})
        prev = dict(self.run(client, None, 'new').entry, rows=2)
        out = self.run(client, prev, 'due', {'Ne Zha (2019)': 'skip'})
        assert out.entry['verdict'] == 'skip' and out.drop and out.rows is None

    def test_indecisive_recheck_keeps_an_included_movie(self):
        client = FakeClient({1: self.MOVIE}, {'u1': [1, 2]})
        prev = dict(self.run(client, None, 'new').entry, rows=2)
        out = self.run(client, prev, 'due', {'Ne Zha (2019)': 'pending'})
        assert out.entry['verdict'] == 'include' and 'not settled' in out.entry['note'] and not out.drop


@pytest.mark.unittest
def test_listing_is_retried(monkeypatch):
    monkeypatch.setattr(IDX.time, 'sleep', lambda s: None)
    calls = {'n': 0}

    class Flaky(FakeClient):
        def movie_list(self):
            calls['n'] += 1
            if calls['n'] < 3:
                raise IDX.SiteError('https://fancaps.net/movies/showList.php?s=1 failed: HTTP 500')
            return super().movie_list()

    assert IDX.list_with_retries(Flaky({1: Movie(1, 'A', 'u')}, {})) == {1: Movie(1, 'A', 'u')} and calls['n'] == 3
    with pytest.raises(IDX.SiteError):
        IDX.list_with_retries(Flaky({}, {}), attempts=1) if calls.update(n=0) is None else None


class FakeRepo(RemoteRepo):
    """A hub that keeps the committed files in a directory."""
    store = None

    def __init__(self, repo_id, dry_run=False):
        self.repo_id, self.dry_run = repo_id, dry_run
        self.files, self.head, self.landing_wait = {}, None, None
        self.client = None
        self.commits = []

    def ensure(self, private=True):
        return True

    def refresh(self):
        self.files, self.head = FakeRepo.snapshot()

    @staticmethod
    def snapshot():
        files = {}
        for root, _, names in os.walk(FakeRepo.store):
            for name in names:
                path = os.path.join(root, name)
                files[os.path.relpath(path, FakeRepo.store).replace(os.sep, '/')] = G_hashes(path)
        return files, f'rev{len(FakeRepo.log)}'

    log = []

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


def G_hashes(path):
    from inf.fancaps.mal.remote import file_hashes
    return file_hashes(path)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    FakeRepo.store = str(tmp_path / 'hub')
    FakeRepo.log = []
    os.makedirs(FakeRepo.store)
    monkeypatch.setattr(IDX, 'RemoteRepo', FakeRepo)
    monkeypatch.setattr(IDX, 'safe_hf_hub_download',
                        lambda client, repo_id, name, **kw: os.path.join(FakeRepo.store, name))
    monkeypatch.setattr(IDX, 'configure_hf_http_backend', lambda: None)
    return FakeRepo


@pytest.mark.unittest
class TestSync:
    def movies(self):
        return {i: Movie(i, t, f'u{i}') for i, t in
                {1: 'Ne Zha (2019)', 2: 'Reality Bites (1994)', 3: 'Moon Man (2022)'}.items()}

    def run(self, client, verdicts, **kw):
        IDX.sync('x/y', workers=2, deploy_span=0.0, max_time_limit=None, client=client, sources=FakeSources([ZHA]),
                 llm=None, decider=decider_for(verdicts), **kw)

    def test_full_cycle_resume_and_rechecks(self, hub):
        client = FakeClient(self.movies(), {'u1': list(range(100, 140)), 'u3': list(range(500, 510))})
        verdicts = {'Ne Zha (2019)': 'include', 'Reality Bites (1994)': 'skip', 'Moon Man (2022)': 'pending'}
        self.run(client, verdicts)
        files, head = hub.snapshot()
        assert set(files) == set(G.FILES) | set(G.FIGURE_NAMES) and hub.log
        meta = json.load(open(os.path.join(hub.store, 'meta.json')))
        assert meta['exist_movie_ids'] == [1]
        assert {k: e['verdict'] for k, e in meta['movies'].items()} == {'1': 'include', '2': 'skip', '3': 'pending'}
        assert meta['movies']['1']['rows'] == 40
        assert G.audit_tree(hub.store) == []

        # a second run right away decides nothing and commits nothing
        commits = len(hub.log)
        crawls = client.crawls
        client.counts = 0
        self.run(client, {})
        assert len(hub.log) == commits and client.crawls == crawls
        assert client.counts == 0 or client.counts <= 1  # a fresh probe is not due yet

        # the pending movie is settled a week later; the skipped old movie is not looked at again
        meta = json.load(open(os.path.join(hub.store, 'meta.json')))
        old = (L.now()[:4] and '2020-01-01T00:00:00Z')
        meta['movies']['3']['checked_at'] = old
        json.dump(meta, open(os.path.join(hub.store, 'meta.json'), 'w'))
        # the ledger of the hub changed under us: the table still matches, the hash in meta.json no longer does
        # (a hand edit), so the run starts from the ledger as it is and the next commit repairs the hashes
        self.run(client, {'Moon Man (2022)': 'include'})
        meta = json.load(open(os.path.join(hub.store, 'meta.json')))
        assert meta['movies']['3']['verdict'] == 'include' and meta['movies']['3']['rows'] == 10
        assert meta['exist_movie_ids'] == [1, 3]
        assert G.audit_tree(hub.store) == []

    def test_older_layout_is_written_again(self, hub):
        client = FakeClient(self.movies(), {'u1': list(range(100, 140)), 'u3': list(range(500, 510))})
        verdicts = {'Ne Zha (2019)': 'include', 'Reality Bites (1994)': 'skip', 'Moon Man (2022)': 'skip'}
        self.run(client, verdicts)
        commits = len(hub.log)
        self.run(client, {})
        assert len(hub.log) == commits  # nothing changed, nothing committed
        meta_path = os.path.join(hub.store, 'meta.json')
        meta = json.load(open(meta_path))
        meta['format_version'] = G.FORMAT_VERSION - 1
        json.dump(meta, open(meta_path, 'w'))
        with open(os.path.join(hub.store, 'README.md'), 'w') as f:
            f.write('stale card')
        self.run(client, {})
        assert len(hub.log) == commits + 1
        assert open(os.path.join(hub.store, 'README.md')).read().startswith('---')
        assert G.audit_tree(hub.store) == []

    def test_partial_listing_is_refused(self, hub):
        client = FakeClient(self.movies(), {'u1': [1], 'u3': [2]})
        self.run(client, {'Ne Zha (2019)': 'include', 'Reality Bites (1994)': 'skip', 'Moon Man (2022)': 'include'})
        client.movies = {1: client.movies[1]}
        with pytest.raises(Exception, match='partial listing'):
            self.run(client, {})

    def test_failed_movie_is_left_for_the_next_run(self, hub):
        client = FakeClient(self.movies(), {'u1': [1, 2], 'u3': [3]})

        def decider(sources, llm, title, count_images, previous=None):
            if title.startswith('Moon'):
                raise RuntimeError('MAL search http 503')
            return decider_for({'Ne Zha (2019)': 'include', 'Reality Bites (1994)': 'skip'})(
                sources, llm, title, count_images, previous)

        IDX.sync('x/y', workers=1, deploy_span=0.0, max_time_limit=None, client=client, sources=FakeSources([ZHA]),
                 llm=None, decider=decider)
        meta = json.load(open(os.path.join(hub.store, 'meta.json')))
        assert set(meta['movies']) == {'1', '2'}  # the failed movie is not recorded, so it is tried again
