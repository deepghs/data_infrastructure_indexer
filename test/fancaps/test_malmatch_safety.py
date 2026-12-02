import io

import pytest
import requests

from inf.fancaps.mal.audit import check_tables
from inf.fancaps.mal.covers import CoverStore
from inf.fancaps.mal.render import Index, link, render_show
from inf.fancaps.mal.safety import (host_in, is_http_url, is_text_response, public_host, read_limited,
                                    safe_link_target)
from inf.fancaps.mal.sources import Sources
from inf.fancaps.mal.tables import Store
from test.fancaps.test_malmatch_pages import RENDER_META, _anime, _show


@pytest.mark.unittest
class TestUrlGuards:
    @pytest.mark.parametrize('url', [
        'http://127.0.0.1/', 'http://localhost/', 'http://169.254.169.254/latest/meta-data/', 'http://10.0.0.5/',
        'http://192.168.1.1:8080/', 'http://[::1]/', 'http://0.0.0.0/', 'file:///etc/passwd', 'ftp://example.com/',
        'javascript:alert(1)', 'not a url', ''])
    def test_non_public_or_non_http_addresses_are_refused(self, url):
        assert not public_host(url)

    def test_a_public_address_is_accepted(self):
        assert public_host('https://8.8.8.8/')

    def test_host_allow_lists(self):
        assert host_in('https://cdn.myanimelist.net/images/a.jpg', ('cdn.myanimelist.net',))
        assert not host_in('https://cdn.myanimelist.net.evil.example/a.jpg', ('cdn.myanimelist.net',))
        assert not host_in('https://evil.example/cdn.myanimelist.net', ('cdn.myanimelist.net',))
        assert not host_in(None, ('cdn.myanimelist.net',)) and not is_http_url('//cdn.myanimelist.net/a')

    @pytest.mark.parametrize('url, expected', [
        ('https://myanimelist.net/anime/1/A(b)', 'https://myanimelist.net/anime/1/A%28b%29'),
        ('https://x.example/a b', 'https://x.example/a%20b'),
        ('https://x.example/a"onmouseover="x', 'https://x.example/a%22onmouseover%3D%22x'.replace('%3D', '=')),
        ('https://x.example/<script>', 'https://x.example/%3Cscript%3E'),
        ('javascript:alert(1)', None), ('data:text/html,hi', None), ('https://x.example/\nx', None), (None, None)])
    def test_link_targets_cannot_break_out(self, url, expected):
        assert safe_link_target(url) == expected


class _Response:
    def __init__(self, chunks, headers=None):
        self._chunks, self.headers = chunks, headers or {}

    def iter_content(self, chunk_size=0):
        yield from self._chunks


@pytest.mark.unittest
class TestBodyLimits:
    def test_a_body_within_the_limit_is_read(self):
        assert read_limited(_Response([b'ab', b'cd']), 10) == b'abcd'

    def test_a_longer_body_is_refused_without_reading_it_all(self):
        assert read_limited(_Response([b'x' * 6, b'x' * 6]), 10) is None

    def test_a_declared_length_is_enough_to_refuse(self):
        assert read_limited(_Response([b'x'], {'Content-Length': '999'}), 10) is None

    def test_only_text_types_are_pages(self):
        ok = requests.Response()
        ok.headers['Content-Type'] = 'text/html; charset=utf-8'
        binary = requests.Response()
        binary.headers['Content-Type'] = 'application/octet-stream'
        assert is_text_response(ok) and not is_text_response(binary)


@pytest.mark.unittest
class TestFetching:
    def test_web_fetch_refuses_internal_addresses_without_any_request(self, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError('a request was made')

        monkeypatch.setattr('inf.fancaps.mal.sources.request', boom)
        for url in ('http://169.254.169.254/latest/meta-data/', 'http://localhost:8080/', 'file:///etc/passwd'):
            assert Sources().web_fetch(url)['error'].startswith('refused')

    def test_web_fetch_does_not_follow_a_redirect_to_an_internal_address(self, monkeypatch):
        monkeypatch.setattr('inf.fancaps.mal.sources.public_host', lambda url: 'metadata' not in url)
        calls = []

        class Redirect:
            status_code = 302
            headers = {'Location': 'http://metadata.internal/secret'}

            def close(self):
                pass

        def fake_request(method, url, *args, **kwargs):
            calls.append(url)
            return Redirect()

        monkeypatch.setattr('inf.fancaps.mal.sources.request', fake_request)
        result = Sources().web_fetch('https://example.org/start')
        assert result['error'].startswith('refused') and calls == ['https://example.org/start']

    def test_covers_only_come_from_the_mal_image_host(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError('a request was made')

        monkeypatch.setattr('inf.fancaps.mal.covers.request', boom)
        store = CoverStore(str(tmp_path), set())
        for url in ('https://evil.example/a.jpg', 'http://cdn.myanimelist.net/a.jpg',
                    'https://cdn.myanimelist.net.evil.example/a.jpg', 'http://169.254.169.254/x.jpg'):
            assert store.ensure(5, url) is None

    def test_an_oversized_image_is_refused(self, tmp_path, monkeypatch):
        from PIL import Image
        buffer = io.BytesIO()
        Image.new('RGB', (5000, 5000)).save(buffer, 'JPEG')

        class Fake:
            status_code = 200
            headers = {}

            def iter_content(self, chunk_size=0):
                yield buffer.getvalue()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr('inf.fancaps.mal.covers.request', lambda *a, **k: Fake())
        assert CoverStore(str(tmp_path), set()).ensure(5, 'https://cdn.myanimelist.net/a.jpg') is None


@pytest.mark.unittest
class TestPublishedLinks:
    def test_a_hostile_url_becomes_bare_text_or_is_encoded(self):
        assert link('x', 'javascript:alert(1)') == 'x'
        assert link('x', 'https://a.example/p(q)') == '[x](https://a.example/p%28q%29)'
        assert link('x', '../README.md') == '[x](../README.md)'

    def test_a_poisoned_mal_url_never_reaches_a_page_attribute(self):
        store = Store()
        store.put_show(*_show(10, 'Show', ['exact'], [1]))
        store.put_anime(_anime(1, 'A', mal_url='javascript:alert(1)', cover_path='covers/000/1.jpg'), [])
        tables = store.tables()
        page = render_show(tables.bangumi[0], Index(tables, RENDER_META))
        assert 'javascript:' not in page

    def test_the_audit_rejects_urls_that_do_not_belong(self):
        store = Store()
        store.put_show(*_show(10, 'Show', ['exact'], [1]))
        store.put_anime(_anime(1, 'A', mal_url='https://evil.example/anime/1'), [])
        tables = store.tables()
        tables.bangumi[0]['fancaps_url'] = 'javascript:alert(1)'
        problems = check_tables(tables)
        assert any('mal_url is not on MyAnimeList' in p for p in problems)
        assert any('fancaps_url is not an http(s) URL' in p for p in problems)


@pytest.mark.unittest
class TestDnsRebinding:
    """A name that is public when checked and internal when connected to must not be reached."""

    @pytest.fixture()
    def server(self, monkeypatch):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr('inf.fancaps.mal.net.time.sleep', lambda seconds: None)
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers.get('Host')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain')
                self.end_headers()
                self.wfile.write(b'internal secret')

            def log_message(self, *args):
                pass

        srv = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        yield srv.server_address[1], seen
        srv.shutdown()

    def test_the_pinned_session_never_connects_to_loopback(self, server):
        from inf.fancaps.mal.safety import public_only_session
        port, seen = server
        with pytest.raises(requests.ConnectionError):
            public_only_session().get(f'http://127.0.0.1:{port}/', timeout=5)
        assert seen == []

    def test_a_name_that_changes_its_answer_is_not_followed(self, server, monkeypatch):
        import socket
        port, seen = server
        answers = []
        real = socket.getaddrinfo

        def rebinding(host, *args, **kwargs):
            if host != 'rebind.test':
                return real(host, *args, **kwargs)
            answers.append(1)
            ip = '93.184.216.34' if len(answers) == 1 else '127.0.0.1'  # public for the check, loopback after
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, port))]

        monkeypatch.setattr(socket, 'getaddrinfo', rebinding)
        result = Sources().web_fetch(f'http://rebind.test:{port}/')
        assert 'error' in result and 'internal secret' not in str(result)
        assert len(answers) >= 2, 'the name was resolved for the check and again when connecting'
        assert seen == []

    def test_a_vetted_address_is_what_the_connection_uses_and_the_host_name_is_kept(self, server, monkeypatch):
        port, seen = server
        monkeypatch.setattr('inf.fancaps.mal.safety.pin_public_address', lambda host, p: '127.0.0.1')
        monkeypatch.setattr('inf.fancaps.mal.sources.public_host', lambda url: True)
        result = Sources().web_fetch(f'http://allowed.test:{port}/x')
        assert result['text'] == 'internal secret'  # reachable only because the (patched) vetting allowed it
        assert seen == [('/x', f'allowed.test:{port}')]

    def test_a_configured_proxy_falls_back_to_the_checked_lookup(self, monkeypatch):
        from inf.fancaps.mal.safety import public_only_session, session_for
        pinned = public_only_session()
        monkeypatch.setenv('https_proxy', 'http://proxy.example:3128')
        monkeypatch.delenv('no_proxy', raising=False)
        monkeypatch.delenv('NO_PROXY', raising=False)
        assert session_for('https://example.org/', pinned) is None
        for name in ('https_proxy', 'HTTPS_PROXY', 'http_proxy', 'HTTP_PROXY', 'all_proxy', 'ALL_PROXY'):
            monkeypatch.delenv(name, raising=False)
        assert session_for('https://example.org/', pinned) is pinned

    def test_a_bare_no_proxy_setting_does_not_switch_pinning_off(self, monkeypatch):
        """Regression: NO_PROXY alone makes the proxy table non-empty although no proxy applies."""
        from inf.fancaps.mal.safety import public_only_session, session_for
        pinned = public_only_session()
        for name in ('https_proxy', 'HTTPS_PROXY', 'http_proxy', 'HTTP_PROXY', 'all_proxy', 'ALL_PROXY'):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv('NO_PROXY', 'localhost,127.0.0.1,intranet.example')
        assert session_for('http://rebind.test:8000/', pinned) is pinned
