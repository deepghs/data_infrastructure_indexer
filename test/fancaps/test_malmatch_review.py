import json

import pytest

from inf.fancaps.mal import review as RV
from inf.fancaps.mal.audit import check_tables
from inf.fancaps.mal.conflicts import find_conflicts, resolve_conflicts
from inf.fancaps.mal.showlevel import rule_decide
from inf.fancaps.mal.tables import Store, bangumi_row, episode_rows
from inf.fancaps.mal.text import season_markers
from inf.fancaps.malmatch import REVIEW_DUE, REVIEW_RECHECK, plan_work, recheck_reason
from test.fancaps.test_malmatch_pages import _anime, _show


def cand(mal_id, title, eps, english=None, year=2020, status='Finished Airing'):
    return dict(mal_id=mal_id, title=title, english=english, japanese=None, synonyms=[], type='TV', episodes=eps,
                status=status, aired_from=f'{year}-04-01')


def show(title, n, labels=None, bid=1):
    labels = labels or [f'Episode {k}' for k in range(1, n + 1)]
    return dict(id=bid, title=title, url='https://fancaps.net/s/1', shots=[700] * n,
                episodes=[dict(id=bid * 1000 + k, title=t, url=f'https://fancaps.net/e/{k}') for k, t in
                          enumerate(labels, 1)])


@pytest.mark.unittest
class TestStrictRule:
    def test_a_sequel_number_is_never_overlooked(self):
        assert season_markers('Record of Ragnarok II') != season_markers('Record of Ragnarok III')
        cands = [cand(3, 'Shuumatsu no Walkure III', 15, 'Record of Ragnarok III'),
                 cand(2, 'Shuumatsu no Walkure II', 10, 'Record of Ragnarok II')]
        assert rule_decide(show('Record of Ragnarok II', 15), cands) is None  # II has 10 episodes, III is not II

    def test_the_exact_title_up_to_punctuation_with_the_exact_count(self):
        cands = [cand(9, 'Kimi to Idol Precure', 12, 'You and Idol Precure♪')]
        assert rule_decide(show('You and Idol Precure', 12), cands) == 9
        assert rule_decide(show('You and Idol Precure', 13), cands) is None

    def test_two_entries_with_the_title_leave_doubt(self):
        cands = [cand(1, 'Astro Boy', 52, year=1980), cand(2, 'Astro Boy', 193, year=1963)]
        assert rule_decide(show('Astro Boy', 52), cands) is None

    def test_a_similar_title_is_not_enough(self):
        assert rule_decide(show('Hakuoki: Demon of the Fleeting Blossom', 12),
                           [cand(5, 'Hakuouki', 12, 'Hakuoki ~Demon of the Fleeting Blossom~ Season 1')]) is None

    def test_fewer_episodes_only_with_plain_distinct_labels(self):
        cands = [cand(4, 'Show', 12)]
        assert rule_decide(show('Show', 3, ['Episode 1', 'Episode 5', 'Episode 12']), cands) == 4
        assert rule_decide(show('Show', 3, ['Episode 1', 'Special', 'Episode 12']), cands) is None
        assert rule_decide(show('Show', 2, ['Episode 1', 'Episode 13']), cands) is None

    def test_year_tag(self):
        cands = [cand(4, 'Show', 2, year=2010)]
        assert rule_decide(show('Show (2010)', 2), cands) == 4
        assert rule_decide(show('Show (2015)', 2), cands) is None


def review_of(s, pairs_list, verdict='match', date='2026-12-03'):
    r = dict(title=s['title'], verdict=verdict, episode_ids=[e['id'] for e in s['episodes']], evidence='frames',
             reviewed_at=date)
    if verdict == 'match':
        r['episodes'] = [dict(pairs=p) for p in pairs_list]
    return r


@pytest.mark.unittest
class TestReviews:
    def test_the_shipped_file_is_valid(self):
        assert isinstance(RV.load_reviews(), dict)

    @pytest.mark.parametrize('bad', [
        dict(title='x', verdict='match', episode_ids=[1, 2], episodes=[dict(pairs=[[5, 1]])], evidence='e',
             reviewed_at='d'),                                            # not aligned
        dict(title='x', verdict='match', episode_ids=[1], episodes=[dict(pairs=[[5, -1]])], evidence='e',
             reviewed_at='d'),                                            # negative episode
        dict(title='x', verdict='match', episode_ids=[1], episodes=[dict(pairs=[])], evidence='e', reviewed_at='d'),
        dict(title='x', verdict='maybe', episode_ids=[1], evidence='e', reviewed_at='d'),
    ])
    def test_malformed_reviews_are_refused(self, tmp_path, bad):
        path = tmp_path / 'r.json'
        path.write_text(json.dumps({'1': bad}))
        with pytest.raises(ValueError):
            RV.load_reviews(str(path))

    def test_outcome_and_staleness(self):
        s = show('Digimon Adventure tri', 3)
        r = review_of(s, [[[25687, 1]], [[25687, 1]], [[32108, 0]]])
        r['episodes'][0]['note'] = 'part 1 of 2 of the film'
        assert RV.review_for({1: r}, s) is r
        out = RV.outcome(s, r)
        assert out['status'] == 'exact' and out['mal_ids'] == [25687, 32108] and out['method'] == 'reviewed'
        row = bangumi_row(s, out, 'h', '2026-12-03T00:00:00Z', 2)
        eps = episode_rows(s, out)
        assert row['reviewed_at'] == '2026-12-03' and eps[0]['note'].startswith('part 1')
        assert eps[2]['mal_pairs'] == [dict(anime_id=32108, episode_id=0)]
        grown = show('Digimon Adventure tri', 4)
        assert RV.review_for({1: r}, grown) is None  # a new episode nobody looked at: back to the normal match

    def test_plan(self):
        s = show('Rick and Morty: The Anime', 2)
        r = review_of(s, None, verdict='not_on_mal')
        store = Store()
        from inf.fancaps.mal.inputs import input_hash
        h = input_hash(s)
        assert plan_work([s], store, 6.5, 90, None, {1: r})[0][1] == REVIEW_DUE
        out = RV.outcome(s, r)
        store.put_show(dict(bangumi_row(s, out, h, '2026-12-03T00:00:00Z', 2)), episode_rows(s, out))
        assert plan_work([s], store, 6.5, 90, None, {1: r}) == []
        store.bangumi[1] = dict(store.bangumi[1], checked_at='2026-01-01T00:00:00Z')
        assert plan_work([s], store, 6.5, 90, None, {1: r})[0][1] == REVIEW_RECHECK


@pytest.mark.unittest
def test_rule_decisions_of_the_old_rule_are_due_again():
    row = dict(input_hash='h', pipeline_version=1, status='exact', checked_at='2026-12-01T00:00:00Z',
               method='rule+code')
    assert recheck_reason(row, 'h', False, 6.5, 90) == 'decided by the old, looser rule'
    assert recheck_reason(dict(row, method='agent+code'), 'h', False, 6.5, 90) is None
    assert recheck_reason(dict(row, pipeline_version=2), 'h', False, 6.5, 90) is None


def conflict_store():
    store = Store()
    store.put_anime(_anime(2043, "Cat's Eye", episodes=4), [])
    a = _show(10, "Cat's Eye", ['exact', 'exact'], [2043])
    b = _show(11, "Cat's Eye Season 2", ['exact', 'exact'], [2043])
    store.put_show(*a)
    store.put_show(*b)
    return store


@pytest.mark.unittest
class TestConflicts:
    def test_two_shows_claiming_the_same_episodes_both_give_them_back(self):
        store = conflict_store()
        assert set(find_conflicts(store)) == {10, 11}
        taken = resolve_conflicts(store)
        assert taken == {10: 2, 11: 2}
        assert store.bangumi[11]['status'] == 'unresolved' and store.bangumi[11]['mal_ids'] == []
        assert store.bangumi[11]['candidate_mal_ids'] == [2043]
        assert 'also claimed by show 10' in store.episodes[11][0]['note']
        assert check_tables(store.tables()) == []

    def test_the_same_upload_twice_is_kept(self):
        store = Store()
        store.put_anime(_anime(1, 'Attack on Titan'), [])
        store.put_show(*_show(10, 'Attack On Titan', ['exact', 'exact'], [1]))
        store.put_show(*_show(11, 'Attack on Titan', ['exact', 'exact'], [1]))
        assert find_conflicts(store) == {}

    def test_a_reviewed_show_keeps_its_claim(self):
        store = conflict_store()
        store.bangumi[10] = dict(store.bangumi[10], method='reviewed', reviewed_at='2026-12-03')
        assert set(find_conflicts(store)) == {11}

    def test_claims_taken_back_on_a_view_come_back_once_the_stale_claim_is_gone(self):
        store = conflict_store()
        view = store.view()
        assert resolve_conflicts(view) == {10: 2, 11: 2}
        assert store.bangumi[10]['status'] == 'exact' and store.episodes[10][0]['status'] == 'exact'
        # show 11 is decided again in the same run and no longer claims the episodes of show 10
        store.put_show(*_show(11, "Cat's Eye Season 2", ['unresolved', 'unresolved'], []))
        assert resolve_conflicts(store.view()) == {}
        assert store.bangumi[10]['status'] == 'exact'


@pytest.mark.unittest
def test_reviews_are_applied_before_the_judges_are_asked():
    from inf.fancaps.mal.inputs import input_hash
    fresh = show('Some New Show', 2, bid=9)
    reviewed = show("Cat's Eye Season 2", 2, bid=3)
    store = Store()
    plan = plan_work([fresh, reviewed], store, 6.5, 90, None, {3: review_of(reviewed, [[[2043, 37]], [[2043, 38]]])})
    assert [(s['id'], reason) for s, reason, _ in plan] == [(3, REVIEW_DUE), (9, 'new')]
    assert plan[0][2] == input_hash(reviewed)
