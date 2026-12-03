import json

import pytest

from inf.fancaps.movies import index as IDX
from inf.fancaps.movies import ledger as L
from inf.fancaps.movies import review as RV
from inf.fancaps.movies.mal import verify as V
from inf.fancaps.movies.site import Movie
from test.fancaps.movies.test_judge_stage_index import FakeClient, FakeSources, ZHA, decider_for
import os

from inf.fancaps.movies.mal import stage as G
from inf.fancaps.movies.mal.tables import Tables
from test.fancaps.movies.test_malmatch import FakeSources as MalSources
from test.fancaps.movies.test_malmatch import MONO, OTHER, STAMP, anime_rows, ledger_entry, raw, run
from test.fancaps.movies.test_malmatch import ZHA as ZHA_RAW
from test.fancaps.movies.test_malmatch import hub  # noqa: F401


def review(verdict, title, ids=(), note=None):
    r = dict(title=title, verdict=verdict, mal_ids=list(ids), reviewed_at='2026-12-03', evidence='frames and MAL')
    if note:
        r['note'] = note
    return r


@pytest.mark.unittest
class TestLoad:
    def test_the_shipped_file_is_valid(self):
        reviews = RV.load_reviews()
        assert reviews and all(r['verdict'] in RV.KINDS for r in reviews.values())

    @pytest.mark.parametrize('bad', [
        review('match', 'X'),                        # a match without entries
        review('not_on_mal', 'X', [3]),              # a negative with entries
        dict(review('match', 'X', [3]), evidence=''),  # no evidence
        review('maybe', 'X'),                        # unknown verdict
        review('match', 'X', [3, 3]),                # repeated entry
    ])
    def test_malformed_reviews_are_refused(self, tmp_path, bad):
        path = tmp_path / 'r.json'
        path.write_text(json.dumps({'1': bad}))
        with pytest.raises(ValueError):
            RV.load_reviews(str(path))

    def test_a_renamed_movie_is_not_covered(self):
        reviews = {1: review('match', 'Ne Zha (2019)', [1])}
        assert RV.review_for(reviews, 1, 'Ne Zha (2019)') is not None
        assert RV.review_for(reviews, 1, 'Ne Zha 2 (2025)') is None


MOVIE = Movie(1, 'Ne Zha (2019)', 'u1')


def pending_entry():
    return dict(title=MOVIE.title, url=MOVIE.url, verdict='pending', reason='judges_disagree', method='agent',
                mal_ids=[], candidate_mal_ids=[1], input_hash=L.input_hash(MOVIE.title),
                pipeline_version=L.PIPELINE_VERSION, checked_at=L.now(), rows=0)


def plan(ledger, reviews, full_recheck_days=90.0):
    return IDX.plan_work({1: MOVIE}, ledger, 2026, 6.5, full_recheck_days, 7.0, None, reviews)


@pytest.mark.unittest
class TestIndex:
    def process(self, client, prev, reason, rv, verdicts=None):
        return IDX.process_movie(client, FakeSources([ZHA]), None, MOVIE, prev, reason, L.now(),
                                 decider_for(verdicts or {MOVIE.title: 'skip'}), rv)

    def test_a_reviewed_match_is_taken_in_and_read(self):
        rv = review('match', MOVIE.title, [1])
        assert plan({'1': pending_entry()}, {1: rv}) == [(MOVIE, IDX.REVIEW_DUE)]
        client = FakeClient({1: MOVIE}, {'u1': list(range(100, 140))})
        out = self.process(client, pending_entry(), IDX.REVIEW_DUE, rv)
        e = out.entry
        assert (e['verdict'], e['reason'], e['method'], e['mal_ids']) == ('include', 'reviewed', 'reviewed', [1])
        assert out.rows.num_rows == 40 and client.crawls == 1
        e['rows'] = 40
        assert RV.applied(e, rv)
        assert plan({'1': e}, {1: rv}) == []  # applied: no decision again, the gallery was just probed

    def test_a_reviewed_match_is_never_decided_again(self):
        rv = review('match', MOVIE.title, [1])
        e = dict(pending_entry(), **RV.ledger_fields(rv), rows=40, probed_at=L.now(),
                 checked_at='2020-01-01T00:00:00Z')
        assert plan({'1': e}, {1: rv}) == []

    def test_not_anime_is_discarded_and_left_alone(self):
        rv = review('not_anime', MOVIE.title)
        client = FakeClient({1: MOVIE}, {'u1': [1]})
        out = self.process(client, pending_entry(), IDX.REVIEW_DUE, rv)
        assert (out.entry['verdict'], out.entry['reason']) == ('skip', 'not_anime') and out.rows is None
        assert client.crawls == 0
        old = dict(out.entry, checked_at='2020-01-01T00:00:00Z')
        assert plan({'1': old}, {1: rv}) == []  # never asked again

    def test_a_reviewed_negative_is_asked_again_after_the_interval(self):
        rv = review('not_on_mal', MOVIE.title)
        e = dict(pending_entry(), **RV.ledger_fields(rv), checked_at='2020-01-01T00:00:00Z')
        assert plan({'1': e}, {1: rv}) == [(MOVIE, IDX.REVIEW_RECHECK)]
        client = FakeClient({1: MOVIE}, {'u1': list(range(100, 110))})
        kept = self.process(client, e, IDX.REVIEW_RECHECK, rv, {MOVIE.title: 'pending'})
        assert kept.entry['verdict'] == 'skip' and kept.entry['method'] == 'reviewed' and kept.rows is None
        added = self.process(client, e, IDX.REVIEW_RECHECK, rv, {MOVIE.title: 'include'})
        assert added.entry['verdict'] == 'include' and added.entry['overrides_review'] == '2026-12-03'
        assert added.rows.num_rows == 10
        added.entry['rows'] = 10
        assert all(reason != IDX.REVIEW_DUE for _, reason in plan({'1': added.entry}, {1: rv}))


@pytest.mark.unittest
class TestMalmatch:
    def test_reviewed_rows(self):
        anime = anime_rows(raw(1258, 'Saint Seiya: Kamigami no Atsuki Tatakai', 1988, 45))
        rv = review('match', 'Saint Seiya (1998)', [1258], note='year in the title is wrong')
        entry = dict(ledger_entry('include', 'Saint Seiya (1998)', [1258], rows=1378), **RV.ledger_fields(rv))
        row = V.movie_row(5332, entry, anime)  # the year check alone would leave it unresolved
        assert (row['status'], row['evidence'], row['note']) == ('exact', 'reviewed', 'year in the title is wrong')
        neg = dict(ledger_entry('skip', 'A Red Turtle'), **RV.ledger_fields(review('not_on_mal', 'A Red Turtle')))
        row = V.movie_row(1469, neg, {})
        assert row['status'] == 'not_on_mal' and row['note'].startswith('reviewed by hand')
        live = dict(ledger_entry('skip', 'Miller'), **RV.ledger_fields(review('not_anime', 'Miller')))
        assert V.movie_row(4430, live, {}) is None
        assert STAMP


@pytest.mark.unittest
def test_a_movie_reviewed_as_live_action_leaves_the_tables(hub, tmp_path, monkeypatch):  # noqa: F811
    ledger = {10: ledger_entry('include', 'Ne Zha (2019)', [1], rows=3300),
              7: ledger_entry('pending', 'Odd Film', cands=[5], reason='unsettled', method='agent')}
    sources = MalSources([ZHA_RAW, MONO, OTHER])
    run(tmp_path, monkeypatch, ledger, sources)
    assert {m['fancaps_movie_id'] for m in Tables.read(hub.store).movies} == {10, 7}
    ledger[7] = dict(ledger_entry('skip', 'Odd Film'), **RV.ledger_fields(review('not_anime', 'Odd Film')))
    run(tmp_path, monkeypatch, ledger, sources)
    tables = Tables.read(hub.store)
    assert {m['fancaps_movie_id'] for m in tables.movies} == {10}
    assert [r['mal_id'] for r in tables.mal_anime] == [1]  # the candidate of the discarded movie is pruned
    assert '1 more were reviewed as live action' in open(os.path.join(hub.store, 'README.md')).read()
    assert G.audit_tree(hub.store, set()) == []


@pytest.mark.unittest
class TestStrictMovieRule:
    def test_similar_is_not_exact(self):
        from inf.fancaps.movies import judge as J
        hit = raw(7, 'Puss in Boots', 2011, 90, english='Puss in Boots')
        hit = dict(mal_id=7, title='Puss in Boots', english=None, aired_from='2011-01-01', duration_sec=5400,
                   episodes=1)
        assert J.rule_decide('Puss in Boots (2011)', [hit], 2700) == 7
        assert J.rule_decide('Puss in Boots 2 (2011)', [hit], 2700) is None   # a different title
        assert J.rule_decide('Puss in Boots (2011)', [hit], 900) is None      # the length does not fit
        assert J.rule_decide('Puss in Boots (2011)', [hit], None) is None     # the length is unknown
        twin = dict(hit, mal_id=8)
        assert J.rule_decide('Puss in Boots (2011)', [hit, twin], 2700) is None

    def test_old_rule_inclusions_are_due(self):
        e = dict(title='X (2020)', verdict='include', reason='title_and_year', method='rule', mal_ids=[1],
                 input_hash=L.input_hash('X (2020)'), pipeline_version=1, checked_at=L.now())
        assert L.recheck_reason(e, L.input_hash('X (2020)'), 2020, 2026, 6.5, 90) == L.OLD_RULE
        assert L.recheck_reason(dict(e, method='agent'), L.input_hash('X (2020)'), 2020, 2026, 6.5, 90) is None

    def test_an_unsettled_recheck_of_an_old_rule_movie_leaves_it_open(self):
        client = FakeClient({1: MOVIE}, {'u1': [1, 2]})
        prev = dict(pending_entry(), verdict='include', reason='title_and_year', method='rule', mal_ids=[1],
                    rows=2, pipeline_version=1)
        out = IDX.process_movie(client, FakeSources([ZHA]), None, MOVIE, prev, L.OLD_RULE, L.now(),
                                decider_for({MOVIE.title: 'pending'}), None)
        assert out.entry['verdict'] == 'pending' and out.drop


@pytest.mark.unittest
def test_movies_sharing_an_entry_without_proof_are_taken_back():
    from inf.fancaps.movies.mal.conflicts import resolve_conflicts
    base = dict(status='exact', method='agent', evidence='consensus', length=None, duration_ratio=None, note=None,
                candidate_mal_ids=[])
    rows = {1: dict(base, fancaps_movie_id=1, fancaps_title='Puss In Boots', mal_ids=[2279], fancaps_image_count=2708),
            2: dict(base, fancaps_movie_id=2, fancaps_title='Puss in Boots (1969)', mal_ids=[2279],
                    fancaps_image_count=2400),
            3: dict(base, fancaps_movie_id=3, fancaps_title='Akira (1988)', mal_ids=[47], fancaps_image_count=3700),
            4: dict(base, fancaps_movie_id=4, fancaps_title='Akira', mal_ids=[47], fancaps_image_count=3690)}
    out = resolve_conflicts(rows)
    assert out[3]['status'] == out[4]['status'] == 'exact'          # the same film uploaded twice
    assert out[1]['status'] == out[2]['status'] == 'unresolved'     # same title, different film (remake)
    rows[2] = dict(rows[2], method='reviewed')
    out = resolve_conflicts(rows)
    assert out[2]['status'] == 'exact' and out[1]['status'] == 'unresolved'
