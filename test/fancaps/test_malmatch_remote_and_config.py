import datetime
import hashlib

import pytest

from inf.fancaps.mal.config import ConfigError, load_llm_config
from inf.fancaps.malmatch import recheck_reason
from inf.fancaps.mal.remote import RemoteRepo, file_hashes, same_content
from inf.fancaps.mal.tables import PIPELINE_VERSION


@pytest.mark.unittest
class TestConfig:
    GOOD = {'MALMATCH_LLM_BASE_URL': 'https://llm.example/v1/', 'MALMATCH_LLM_API_KEY': 'k',
            'MALMATCH_LLM_MODELS': ' model-a , model-b '}

    def test_reads_two_models(self):
        config = load_llm_config(self.GOOD)
        assert config.models == ['model-a', 'model-b'] and config.base_url == 'https://llm.example/v1'
        assert config.search_url is None

    def test_missing_names_are_listed_without_values(self):
        with pytest.raises(ConfigError) as info:
            load_llm_config({'MALMATCH_LLM_API_KEY': 'secret-value'})
        assert 'MALMATCH_LLM_BASE_URL' in str(info.value) and 'secret-value' not in str(info.value)

    @pytest.mark.parametrize('models', ['only-one', 'same,same', 'a,b,c'])
    def test_exactly_two_different_models(self, models):
        with pytest.raises(ConfigError, match='exactly two'):
            load_llm_config(dict(self.GOOD, MALMATCH_LLM_MODELS=models))


@pytest.mark.unittest
class TestRemoteHashes:
    def test_hashes_match_git_blob_and_content(self, tmp_path):
        path = tmp_path / 'f.txt'
        path.write_bytes(b'hello\n')
        h = file_hashes(str(path))
        assert h['sha1'] == 'ce013625030ba8dba906f756967f9e9ca394464a'  # `git hash-object` of "hello\n"
        assert h['sha256'] == hashlib.sha256(b'hello\n').hexdigest()

    def test_same_content_uses_sha256_for_lfs_and_sha1_otherwise(self):
        local = {'sha1': 'a', 'sha256': 'b'}
        assert same_content(local, {'sha1': 'pointer', 'sha256': 'b'})
        assert same_content(local, {'sha1': 'a', 'sha256': None})
        assert not same_content(local, {'sha1': 'pointer', 'sha256': 'other'})
        assert not same_content(local, {'sha1': 'x', 'sha256': None})

    def test_plan_adds_changes_and_deletes_but_leaves_the_hub_files_and_kept_covers(self, tmp_path):
        repo = RemoteRepo.__new__(RemoteRepo)
        (tmp_path / 'same.md').write_text('same')
        (tmp_path / 'new.md').write_text('new')
        (tmp_path / 'edit.md').write_text('after')
        same = file_hashes(str(tmp_path / 'same.md'))
        repo.files = {
            'same.md': dict(same), 'edit.md': {'sha1': 'old', 'sha256': None}, 'gone.md': {'sha1': 'x', 'sha256': None},
            '.gitattributes': {'sha1': 'y', 'sha256': None}, 'covers/000/1.jpg': {'sha1': 'z', 'sha256': None},
            'covers/000/2.jpg': {'sha1': 'w', 'sha256': None}}
        files = {name: str(tmp_path / name) for name in ('same.md', 'new.md', 'edit.md')}
        plan = repo.plan(files, keep={'covers/000/1.jpg'})
        assert plan['changed'] == ['edit.md', 'new.md']
        assert plan['deleted'] == ['covers/000/2.jpg', 'gone.md']


@pytest.mark.unittest
class TestRecheck:
    def _row(self, **kw):
        stamp = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=kw.pop('days', 0)))
        row = dict(input_hash='h', pipeline_version=PIPELINE_VERSION, status='exact',
                   checked_at=stamp.strftime('%Y-%m-%dT%H:%M:%SZ'))
        row.update(kw)
        return row

    def test_new_and_changed_shows(self):
        assert recheck_reason(None, 'h', False, 6.5, 90) == 'new'
        assert recheck_reason(self._row(), 'other', False, 6.5, 90) == 'changed on Fancaps'
        assert recheck_reason(self._row(pipeline_version=0), 'h', False, 6.5, 90) == 'new pipeline version'

    def test_a_fresh_exact_verdict_stands(self):
        assert recheck_reason(self._row(days=3), 'h', False, 6.5, 90) is None

    def test_unresolved_and_airing_are_looked_at_again_after_a_week(self):
        assert recheck_reason(self._row(status='unresolved', days=7), 'h', False, 6.5, 90)
        assert recheck_reason(self._row(status='not_on_mal', days=7), 'h', False, 6.5, 90)
        assert recheck_reason(self._row(days=7), 'h', True, 6.5, 90) == 'entry is airing'
        assert recheck_reason(self._row(status='unresolved', days=2), 'h', False, 6.5, 90) is None

    def test_an_old_exact_verdict_expires(self):
        assert recheck_reason(self._row(days=100), 'h', False, 6.5, 90)
