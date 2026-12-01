import pytest

from inf.fancaps.mal.episodes import expand, fancaps_view
from inf.fancaps.mal.text import base_title, exact_title, parse_duration, parse_label, title_year


@pytest.mark.unittest
class TestParseLabel:
    @pytest.mark.parametrize('title, kind, nums, text', [
        ('Episode 12', 'num', [12], ''),
        ('Episode 01: The Apocalypse', 'num', [1], 'The Apocalypse'),
        ('Episode 1 & 2', 'merged', [1, 2], ''),
        ('Episode 42-43', 'merged', [42, 43], ''),
        ('Episode 10.5: Special Program', 'frac', [10.5], 'Special Program'),
        ('OVA 2', 'special', [], 'OVA 2'),
        ('Extra 01', 'special', [], 'Extra 01'),
        ('Something else entirely', 'other', [], 'Something else entirely'),
    ])
    def test_kinds(self, title, kind, nums, text):
        label = parse_label(title)
        assert (label['kind'], label['nums'], label['text']) == (kind, nums, text)

    def test_range_must_increase(self):
        assert parse_label('Episode 5-3')['kind'] != 'merged'


@pytest.mark.unittest
class TestTitles:
    def test_base_title_strips_season_and_year(self):
        assert base_title('Attack on Titan Season 2') == 'Attack on Titan'
        assert base_title('Hunter x Hunter (2011)') == 'Hunter x Hunter'
        assert base_title('Overlord III') == 'Overlord'

    def test_title_year(self):
        assert title_year('Fairy Tail (2014)') == 2014
        assert title_year('Fairy Tail') is None

    def test_exact_title_keeps_punctuation(self):
        assert exact_title('Is the Order a Rabbit?', {'title': 'Is the Order a Rabbit?'})
        assert not exact_title('Is the Order a Rabbit?', {'title': 'Is the Order a Rabbit??'})

    @pytest.mark.parametrize('text, seconds', [
        ('24 min per ep', 1440), ('1 hr 15 min', 4500), ('2 min 30 sec', 150), ('Unknown', None), (None, None)])
    def test_parse_duration(self, text, seconds):
        assert parse_duration(text) == seconds


@pytest.mark.unittest
class TestExpand:
    def test_ranges_and_next(self):
        plan = {'rules': [
            {'pos': '1-3', 'mal_id': 10, 'mal_ep_start': 1},
            {'pos': '4', 'mal_id': 20, 'mal_ep_start': 1},
            {'pos': '5-6', 'mal_id': 10, 'mal_ep_start': 'next'},
        ]}
        assert expand(6, plan) == {1: [[10, 1]], 2: [[10, 2]], 3: [[10, 3]], 4: [[20, 1]], 5: [[10, 4]], 6: [[10, 5]]}

    def test_merged_upload_and_no_mal_episode(self):
        plan = {'rules': [{'pos': '1', 'pairs': [[10, 1], [10, 2]]}, {'pos': '2', 'mal_id': 10, 'mal_ep': None},
                          {'pos': '3', 'unresolved': True, 'why': 'x'}]}
        assert expand(3, plan) == {1: [[10, 1], [10, 2]], 2: [[10, None]], 3: 'unresolved'}

    def test_not_on_mal(self):
        assert expand(2, {'not_on_mal': True}) == {1: 'not_on_mal', 2: 'not_on_mal'}

    def test_patch_keeps_the_rest(self):
        base = expand(5, {'rules': [{'pos': '1-5', 'mal_id': 10, 'mal_ep_start': 1}]})
        patched = expand(5, {'rules': [{'pos': '4-5', 'mal_id': 20, 'mal_ep_start': 1}]}, base)
        assert patched == {1: [[10, 1]], 2: [[10, 2]], 3: [[10, 3]], 4: [[20, 1]], 5: [[20, 2]]}

    @pytest.mark.parametrize('plan, message', [
        ({'rules': [{'pos': '1-2', 'mal_id': 1, 'mal_ep_start': 1}]}, 'uncovered'),
        ({'rules': [{'pos': '1-3', 'mal_id': 1, 'mal_ep_start': 1}, {'pos': '3', 'mal_id': 2, 'mal_ep_start': 1}]},
         'covered twice'),
        ({'rules': [{'pos': '1-9', 'mal_id': 1, 'mal_ep_start': 1}]}, 'outside'),
    ])
    def test_invalid_plans_are_rejected(self, plan, message):
        with pytest.raises(ValueError, match=message):
            expand(3, plan)


@pytest.mark.unittest
def test_fancaps_view_collapses_plain_runs_and_flags_length_outliers():
    episodes = [{'id': i, 'title': f'Episode {i}'} for i in range(1, 7)]
    view = fancaps_view({'episodes': episodes, 'shots': [700, 705, 1400, 702, 698, 701]})
    assert view[0] == 'pos 1-2: Episode 1..2'
    assert 'length ~47 min' in view[1] and view[1].startswith('pos 3: Episode 3')
    assert view[2] == 'pos 4-6: Episode 4..6'
