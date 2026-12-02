import json
import os

import pytest

from inf.fancaps.mal.audit import audit_tree, check_tables
from inf.fancaps.mal.render import RENDER_VERSION, Index, render_site, show_path
from inf.fancaps.mal.snapshot import build_snapshot
from inf.fancaps.mal.tables import Store, cover_path


def _anime(mal_id, title, **extra):
    row = dict(mal_id=mal_id, mal_url=f'https://myanimelist.net/anime/{mal_id}/X', title=title, title_english=title,
               title_japanese=None, type='TV', episodes=2, status='Finished Airing', aired_from='2024-01-01',
               aired_to='2024-03-01', year=2024, season='winter', duration_sec=1440, cover_path=None,
               cover_sha256=None, cover_source_url=None, fetched_at='2026-12-01T00:00:00Z')
    row.update(extra)
    return row


def _show(bid, title, statuses, mal_ids, candidates=(), note=None):
    """A bangumi row and its episode rows; exact episodes map to the first matched entry."""
    rows = []
    for position, status in enumerate(statuses, 1):
        exact = status == 'exact'
        rows.append(dict(
            fancaps_episode_id=bid * 100 + position, fancaps_bangumi_id=bid, position=position,
            fancaps_title=f'Episode {position}', fancaps_url=f'https://fancaps.net/e/{bid}/{position}', image_count=700,
            status=status, mal_pairs=[dict(anime_id=mal_ids[0], episode_id=position)] if exact else [],
            evidence='label' if exact else None, note=None if exact else 'no proof'))
    bangumi = dict(
        fancaps_bangumi_id=bid, fancaps_title=title, fancaps_url=f'https://fancaps.net/s/{bid}',
        fancaps_episode_count=len(statuses), fancaps_image_count=700 * len(statuses),
        fancaps_latest_episode_id=bid * 100 + len(statuses),
        status='exact' if set(statuses) == {'exact'} else 'partial' if 'exact' in statuses else 'unresolved',
        method='rule+code', mal_ids=list(mal_ids), candidate_mal_ids=list(candidates),
        exact_episodes=statuses.count('exact'), unresolved_episodes=statuses.count('unresolved'),
        not_on_mal_episodes=statuses.count('not_on_mal'), note=note, input_hash='h', pipeline_version=1,
        checked_at='2026-12-01T00:00:00Z')
    return bangumi, rows


RENDER_META = dict(generated_at='2026-12-01T00:00:00Z', repository='org/target', source_repo='org/source',
                   source_revision='0123456789abcdef', source_shows=5, endpoint='https://hub.example',
                   render_version=RENDER_VERSION)


@pytest.fixture()
def store():
    s = Store()
    s.put_show(*_show(10, 'Show | with [odd] <chars>', ['exact', 'exact'], [1]))
    s.put_show(*_show(11, 'Second', ['exact', 'unresolved'], [2]))
    s.put_show(*_show(12, 'Third', ['unresolved', 'unresolved'], [], candidates=[3], note='hint'))
    s.put_anime(_anime(1, 'First', cover_path=cover_path(1), cover_sha256=None), [])
    s.put_anime(_anime(2, 'Second', cover_path=None), [dict(
        mal_anime_id=2, mal_episode_id=1, title='Pilot', title_japanese=None, aired='2024-01-01', duration_sec=1440,
        recap=False, filler=False, url='https://myanimelist.net/anime/2/X/episode/1')])
    s.put_anime(_anime(3, 'Third'), [])
    return s


@pytest.fixture()
def staged(store, tmp_path):
    tree = tmp_path / 'tree'
    cover = tree / cover_path(1)  # covers live in the staged tree, as the downloader puts them
    cover.parent.mkdir(parents=True)
    cover.write_bytes(b'jpeg-bytes')
    snapshot = build_snapshot(store, str(tree), RENDER_META, {cover_path(1): str(cover)}, set())
    return str(tree), snapshot, str(cover)


@pytest.mark.unittest
class TestPages:
    def test_rendering_is_deterministic(self, store):
        tables = store.tables()
        assert render_site(tables, RENDER_META) == render_site(tables, RENDER_META)

    def test_every_show_has_a_page_with_links_on_both_sides(self, store):
        tables = store.tables()
        files = render_site(tables, RENDER_META)
        page = files[show_path(11)]
        assert 'https://fancaps.net/s/11' in page and 'https://myanimelist.net/anime/2/X' in page
        assert '[#1 Pilot](https://myanimelist.net/anime/2/X/episode/1)' in page
        assert '❓ unresolved' in page and 'no proof' in page
        assert {'README.md', 'attention/README.md', 'shows/README.md', 'shows/pages/0001.md'} <= set(files)

    def test_markdown_is_escaped(self, store):
        files = render_site(store.tables(), RENDER_META)
        assert 'Show \\| with \\[odd\\] &lt;chars&gt;' in files['README.md']

    def test_root_card_counts_match_the_tables(self, store):
        card = render_site(store.tables(), RENDER_META)['README.md']
        assert '| **total** | **3** | **6** |' in card
        assert 'covers 3 of them (60.0%)' in card

    def test_attention_lists_only_what_is_not_exact(self, store):
        page = render_site(store.tables(), RENDER_META)['attention/README.md']
        assert 'Second' in page and 'Third' in page and 'Show \\|' not in page

    def test_index_knows_every_episode_in_order(self, store):
        index = Index(store.tables(), RENDER_META)
        assert [e['position'] for e in index.episodes[11]] == [1, 2]


@pytest.mark.unittest
class TestAudit:
    def test_a_clean_snapshot_passes(self, staged):
        tree, snapshot, _ = staged
        assert audit_tree(tree, set(snapshot.keep)) == []

    def test_a_tampered_page_is_caught(self, staged):
        tree, snapshot, _ = staged
        path = os.path.join(tree, *show_path(10).split('/'))
        with open(path, 'a') as f:
            f.write('\nsneaky edit\n')
        problems = audit_tree(tree, set())
        assert any('not what the tables render to' in p for p in problems)
        assert any('hash in meta.json' in p for p in problems)

    def test_a_missing_page_is_caught(self, staged):
        tree, _, _ = staged
        os.remove(os.path.join(tree, *show_path(10).split('/')))
        assert any('markdown files differ' in p for p in audit_tree(tree, set()))

    def test_a_stray_page_is_caught(self, staged):
        tree, _, _ = staged
        with open(os.path.join(tree, 'shows', 'stray.md'), 'w') as f:
            f.write('x')
        assert any('markdown files differ' in p for p in audit_tree(tree, set()))

    def test_a_table_changed_after_the_fact_is_caught(self, staged):
        tree, _, _ = staged
        meta_path = os.path.join(tree, 'meta.json')
        meta = json.load(open(meta_path))
        meta['counts']['shows'] = 99
        json.dump(meta, open(meta_path, 'w'))
        assert any('counts do not match' in p for p in audit_tree(tree, set()))

    def test_a_missing_cover_is_caught(self, staged):
        tree, _, cover = staged
        os.remove(cover)
        assert any('cover' in p and 'nowhere' in p for p in audit_tree(tree, set()))

    def test_a_cover_the_repository_holds_is_enough(self, staged):
        tree, _, cover = staged
        os.remove(cover)
        assert audit_tree(tree, {cover_path(1)}) == []

    def test_broken_invariants_are_caught(self, store):
        tables = store.tables()
        next(e for e in tables.episodes if e['status'] == 'exact')['status'] = 'unresolved'  # pairs on it
        problems = check_tables(tables)
        assert any('has pairs' in p for p in problems)
        assert any('does not follow from its episodes' in p or 'exact_episodes' in p for p in problems)

    def test_an_unreferenced_entry_is_caught(self, store):
        tables = store.tables()
        tables.mal_anime.append(_anime(99, 'Nobody points here'))
        assert any('nobody references' in p for p in check_tables(tables))

    def test_snapshot_refuses_a_cover_that_exists_nowhere(self, store, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_snapshot(store, str(tmp_path / 'tree'), RENDER_META, {}, set())

    def test_snapshot_keeps_remote_covers_without_local_files(self, store, tmp_path):
        snapshot = build_snapshot(store, str(tmp_path / 'tree'), RENDER_META, {}, {cover_path(1)})
        assert snapshot.keep == {cover_path(1)} and cover_path(1) not in snapshot.files

    def test_rebuilding_removes_pages_of_shows_that_are_gone(self, store, staged):
        tree, _, cover = staged
        del store.bangumi[10], store.episodes[10]
        store.put_show(*_show(13, 'Fourth', ['exact'], [1]))  # keeps MAL 1 referenced
        build_snapshot(store, tree, RENDER_META, {}, {cover_path(1)})
        assert not os.path.exists(os.path.join(tree, *show_path(10).split('/')))
        assert os.path.exists(cover), 'covers are not generated files and must survive a rebuild'


@pytest.mark.unittest
class TestResume:
    """The tables of a commit are the whole resume state: nothing else has to be kept between runs."""

    @staticmethod
    def _source(bid, title, hash_changed=False):
        episodes = [dict(id=bid * 100 + p, title=f'Episode {p}', url=f'https://fancaps.net/e/{bid}/{p}')
                    for p in (1, 2)]
        return dict(id=bid, title=title, url=f'https://fancaps.net/s/{bid}', episodes=episodes,
                    shots=[700, 701 if not hash_changed else 999])

    def test_state_survives_a_round_trip_through_the_files(self, store, tmp_path):
        from inf.fancaps.mal.tables import Tables
        before = store.tables()
        before.write(str(tmp_path))
        after = Store.from_tables(Tables.read(str(tmp_path))).tables()
        assert after.as_dict() == before.as_dict()

    def test_a_run_from_a_commit_only_does_what_is_left(self, store, tmp_path):
        from inf.fancaps.malmatch import plan_work
        from inf.fancaps.mal.inputs import input_hash
        from inf.fancaps.mal.tables import Tables
        store.tables().write(str(tmp_path))
        resumed = Store.from_tables(Tables.read(str(tmp_path)))
        # the commit was written when shows 10..12 were done; the source has two more and one changed
        shows = [self._source(10, 'a'), self._source(11, 'b'), self._source(12, 'c'),
                 self._source(13, 'new one'), self._source(14, 'newer one')]
        for bid in (10, 11, 12):  # what the earlier run recorded as the input of each show
            resumed.bangumi[bid] = dict(resumed.bangumi[bid], input_hash=input_hash(shows[bid - 10]))
        shows[1] = self._source(11, 'b', hash_changed=True)
        todo = {show['id']: reason for show, reason, _ in plan_work(shows, resumed, 6.5, 90, None)}
        assert todo[14] == 'new' and todo[13] == 'new'
        assert todo[11] == 'changed on Fancaps'
        assert 10 not in todo  # exact and fresh: not matched again
        assert 12 not in todo or todo[12].startswith('unresolved')  # fresh unresolved waits for the recheck age


@pytest.mark.unittest
class TestAbsoluteLinks:
    """The hub resolves no relative link and no image relative to the file, so every link must be absolute."""

    def test_details_link_points_to_the_viewer_page_of_the_show_on_this_hub(self, store):
        files = render_site(store.tables(), RENDER_META)
        assert ('[details](https://hub.example/datasets/org/target/blob/main/shows/000/10.md)'
                in files['README.md'])
        assert ('[details](https://hub.example/datasets/org/target/blob/main/shows/000/11.md)'
                in files['attention/README.md'])

    def test_covers_use_the_raw_file_address(self, store):
        files = render_site(store.tables(), RENDER_META)
        assert 'src="https://hub.example/datasets/org/target/resolve/main/covers/000/1.jpg"' in files['README.md']
        assert 'src="https://hub.example/datasets/org/target/resolve/main/covers/000/1.jpg"' in files[show_path(10)]

    def test_navigation_links_are_absolute_too(self, store):
        files = render_site(store.tables(), RENDER_META)
        page = files[show_path(11)]
        assert '[⬅ all shows](https://hub.example/datasets/org/target/blob/main/shows/README.md)' in page
        assert 'blob/main/shows/pages/0001.md' in files['shows/README.md']

    def test_no_page_contains_a_relative_target(self, store):
        import re
        target = re.compile(r'\]\(([^)\s]*)\)|(?:src|href)="([^"]*)"')
        for path, text in render_site(store.tables(), RENDER_META).items():
            for match in target.finditer(text):
                assert (match.group(1) or match.group(2)).startswith('https://'), (path, match.group(0))

    def test_the_endpoint_comes_from_the_render_meta_not_from_the_code(self, store):
        other = dict(RENDER_META, endpoint='https://other.example', repository='org/else')
        page = render_site(store.tables(), other)['README.md']
        assert 'https://other.example/datasets/org/else/blob/main/shows/000/10.md' in page
        assert 'hub.example' not in page

    def test_the_audit_rejects_a_relative_link(self, staged):
        tree, _, _ = staged
        path = os.path.join(tree, 'README.md')
        with open(path, 'a') as f:
            f.write('\n[details](shows/000/10.md)\n')
        problems = audit_tree(tree, set())
        assert any('is not an absolute http(s) URL' in p and 'README.md' in p for p in problems)

    def test_a_commit_of_an_older_page_shape_still_audits_on_its_tables(self, staged):
        tree, _, _ = staged
        meta_path = os.path.join(tree, 'meta.json')
        meta = json.load(open(meta_path))
        meta['render']['render_version'] = RENDER_VERSION - 1
        json.dump(meta, open(meta_path, 'w'))
        path = os.path.join(tree, 'README.md')
        text = open(path).read().replace('https://hub.example/datasets/org/target/blob/main/', '')
        open(path, 'w').write(text)  # pages of the old shape differ from what this code renders
        problems = audit_tree(tree, set())
        assert not any('README.md' in p and 'render' in p for p in problems)


@pytest.mark.unittest
class TestEpisodeSections:
    """Episodes is one section, each MAL entry a subsection holding only its own episodes."""

    @pytest.fixture()
    def multi(self):
        store = Store()
        bangumi, rows = _show(20, 'Multi', ['exact', 'exact', 'exact', 'exact', 'unresolved', 'not_on_mal'], [1, 2])
        rows[2]['mal_pairs'] = [dict(anime_id=2, episode_id=1)]
        # one upload that holds the last episode of entry 2 and the first of entry 1
        rows[3]['mal_pairs'] = [dict(anime_id=2, episode_id=2), dict(anime_id=1, episode_id=9)]
        bangumi.update(exact_episodes=4, unresolved_episodes=1, not_on_mal_episodes=1, status='partial')
        store.put_show(bangumi, rows)
        store.put_anime(_anime(1, 'First', aired_from='2024-01-01'), [])
        store.put_anime(_anime(2, 'Second', aired_from='2024-06-01'), [])
        tables = store.tables()
        return render_site(tables, RENDER_META)[show_path(20)]

    @staticmethod
    def _sections(page):
        body = page.split('\n## Episodes', 1)[1]
        parts = body.split('\n### ')
        return {part.split('\n', 1)[0]: part for part in parts[1:]}

    def test_one_subsection_per_entry_in_air_order_then_the_unmapped(self, multi):
        titles = list(self._sections(multi))
        assert [t.split(']')[0].lstrip('[') for t in titles[:2]] == ['First', 'Second']
        assert titles[2] == 'Not mapped yet'

    def test_every_episode_is_listed_exactly_once(self, multi):
        body = multi.split('\n## Episodes', 1)[1]
        for position in range(1, 7):
            assert body.count(f'\n| {position} | [Episode {position}]') == 1

    def test_an_entry_is_named_once_in_its_section_and_not_in_every_row(self, multi):
        sections = self._sections(multi)
        first = next(v for k, v in sections.items() if k.startswith('[First]'))
        assert first.count('[First](') == 1  # only the heading; its rows say '#1', '#2' ...
        assert 'Second' not in first

    def test_a_pair_of_another_entry_names_its_entry(self, multi):
        second = next(v for k, v in self._sections(multi).items() if k.startswith('[Second]'))
        row = next(line for line in second.splitlines() if line.startswith('| 4 |'))
        assert '#2' in row and '[First](https://myanimelist.net/anime/1/X) [#9]' in row

    def test_unmapped_episodes_show_their_status_and_note(self, multi):
        unmapped = self._sections(multi)['Not mapped yet']
        assert '❓ unresolved' in unmapped and '🚫 not on MAL' in unmapped and 'no proof' in unmapped

    def test_a_fully_mapped_show_has_no_unmapped_section(self):
        store = Store()
        store.put_show(*_show(21, 'Done', ['exact', 'exact'], [1]))
        store.put_anime(_anime(1, 'First'), [])
        page = render_site(store.tables(), RENDER_META)[show_path(21)]
        assert 'Not mapped yet' not in page and page.count('\n### ') == 1
