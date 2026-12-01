from types import SimpleNamespace

import pytest
import requests
from huggingface_hub.errors import HfHubHTTPError

from inf.fancaps.mal.remote import RemoteRepo, file_hashes


def _error(status):
    response = requests.Response()
    response.status_code = status
    return HfHubHTTPError(f'{status} error', response=response)


class FakeHub:
    """Just enough of the hub for a commit: files with git blob hashes, a head, scripted failures."""

    def __init__(self, files=None):
        self.stored = dict(files or {})  # path -> local file the content came from
        self.head = 'head0'
        self.version = 0
        self.script = []  # one entry per create_commit call: None, ('fail', status) or ('land_then_fail', status)
        self.calls = []

    # the parts of the client RemoteRepo uses
    def dataset_info(self, repo_id):
        return SimpleNamespace(sha=self.head)

    def list_repo_tree(self, repo_id, repo_type=None, recursive=False):
        for path, local in self.stored.items():
            yield SimpleNamespace(path=path, blob_id=file_hashes(local)['sha1'], lfs=None)

    def create_commit(self, repo_id, repo_type, operations, commit_message, parent_commit):
        step = self.script.pop(0) if self.script else None
        adds = sorted(o.path_in_repo for o in operations if hasattr(o, 'path_or_fileobj'))
        deletes = sorted(o.path_in_repo for o in operations if not hasattr(o, 'path_or_fileobj'))
        self.calls.append(dict(parent=parent_commit, adds=adds, deletes=deletes))
        if step and step[0] == 'fail':
            raise _error(step[1])
        if parent_commit != self.head:
            raise _error(412)
        for o in operations:
            if hasattr(o, 'path_or_fileobj'):
                self.stored[o.path_in_repo] = o.path_or_fileobj
            else:
                self.stored.pop(o.path_in_repo, None)
        self.version += 1
        self.head = f'head{self.version}'
        if step and step[0] == 'land_then_fail':
            raise _error(step[1])
        return SimpleNamespace(oid=self.head)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr('inf.fancaps.mal.remote.time.sleep', lambda seconds: None)
    hub = FakeHub()
    r = RemoteRepo.__new__(RemoteRepo)
    r.repo_id, r.dry_run, r.client, r.files, r.head = 'org/target', False, hub, {}, hub.head
    for name in ('a.md', 'b.md'):
        (tmp_path / name).write_text(name)
    files = {name: str(tmp_path / name) for name in ('a.md', 'b.md')}
    return r, hub, files


@pytest.mark.unittest
class TestCommit:
    def test_a_plain_commit(self, repo):
        r, hub, files = repo
        plan = r.plan(files, set())
        assert r.commit(files, plan, 'msg') == 'head1'
        assert set(hub.stored) == {'a.md', 'b.md'} and len(hub.calls) == 1
        assert r.plan(files, set())['changed'] == []  # what it believes the hub holds is what the hub holds

    def test_a_commit_that_landed_behind_a_timeout_is_not_sent_again(self, repo):
        """The incident: the gateway said 504 while the hub went on to finish the commit."""
        r, hub, files = repo
        hub.script = [('land_then_fail', 504)]
        plan = r.plan(files, set())
        assert r.commit(files, plan, 'msg') == 'head1'
        assert len(hub.calls) == 1, 'it must look at the repository instead of sending the commit again'
        assert r.head == 'head1'

    def test_a_rate_limit_then_success(self, repo):
        r, hub, files = repo
        hub.script = [('fail', 429), ('fail', 504)]
        assert r.commit(files, r.plan(files, set()), 'msg') == 'head1'
        assert len(hub.calls) == 3

    def test_a_moved_head_is_followed_and_only_the_rest_is_sent(self, repo, tmp_path):
        r, hub, files = repo
        plan = r.plan(files, set())
        # somebody else's commit lands first and already holds a.md
        hub.stored['a.md'] = files['a.md']
        hub.head = 'someone-else'
        assert r.commit(files, plan, 'msg') == 'head1'
        assert hub.calls[0]['parent'] == 'head0' and hub.calls[0]['adds'] == ['a.md', 'b.md']  # 412
        assert hub.calls[1]['parent'] == 'someone-else' and hub.calls[1]['adds'] == ['b.md']

    def test_a_client_error_is_not_retried(self, repo):
        r, hub, files = repo
        hub.script = [('fail', 403)]
        with pytest.raises(HfHubHTTPError):
            r.commit(files, r.plan(files, set()), 'msg')
        assert len(hub.calls) == 1

    def test_the_last_error_is_raised_when_attempts_run_out(self, repo):
        r, hub, files = repo
        hub.script = [('fail', 504)] * 5
        with pytest.raises(HfHubHTTPError):
            r.commit(files, r.plan(files, set()), 'msg', attempts=3)
        assert len(hub.calls) == 3

    def test_nothing_to_do_sends_nothing(self, repo):
        r, hub, files = repo
        r.commit(files, r.plan(files, set()), 'first')
        assert r.commit(files, r.plan(files, set()), 'again') is None and len(hub.calls) == 1

    def test_a_dry_run_sends_nothing(self, repo):
        r, hub, files = repo
        r.dry_run = True
        assert r.commit(files, r.plan(files, set()), 'msg') is None and hub.calls == []
