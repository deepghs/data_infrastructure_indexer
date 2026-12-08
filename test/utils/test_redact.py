import logging

import pytest
import requests

from inf.utils import session as S
from inf.utils.redact import SecretRedactingFilter, install_log_redaction, redact_secrets

KEY = '42aa0123456789abcdef0123456789abcdef0123456789abcdef27539ff98e0ec3'
URL = (f'https://gelbooru.com/index.php?page=dapi&s=post&q=index&limit=100&json=1&pid=0'
       f'&user_id=1234567&api_key={KEY}')


@pytest.mark.unittest
class TestRedactSecrets:
    @pytest.mark.parametrize('text, expected', [
        (URL, 'https://gelbooru.com/index.php?page=dapi&s=post&q=index&limit=100&json=1&pid=0'
              '&user_id=***&api_key=***'),
        ("url: /posts.json?login=someone&api_key=abc')", "url: /posts.json?login=***&api_key=***')"),
        ('Authorization failed, token=xyz password=hunter2', 'Authorization failed, token=*** password=***'),
        ('API_KEY=ABC&apikey=def', 'API_KEY=***&apikey=***'),
        ('Proxy pool enabled: http://brd-customer-x-zone-y:s3cr3t@brd.superproxy.io:33335',
         'Proxy pool enabled: http://***@brd.superproxy.io:33335'),
        ('proxy http://user:pa:ss@w@rd@host.example:22225/x', 'proxy http://***@host.example:22225/x'),
        ("'https://u:p@h.example?q=1'", "'https://***@h.example?q=1'"),
        ('http://brd-u:p?a#s@s@brd.superproxy.io:33335/ ok', 'http://***@brd.superproxy.io:33335/ ok'),
        ('socks5://u:pa%40ss$&!*@10.0.0.1:1080', 'socks5://***@10.0.0.1:1080'),
    ])
    def test_values_are_replaced(self, text, expected):
        assert redact_secrets(text) == expected

    @pytest.mark.parametrize('text', [
        'return sync(repository=repository, site_apikey=site_apikey, x=1)',  # code in a traceback, no value
        'monkey=banana&pid=3', 'page=dapi&s=tag', '', None,
    ])
    def test_other_text_is_left_alone(self, text):
        assert redact_secrets(text) == text


@pytest.mark.unittest
def test_the_root_logger_redacts_every_record(caplog):
    install_log_redaction()
    install_log_redaction()  # idempotent
    assert sum(isinstance(f, SecretRedactingFilter) for f in logging.getLogger().filters) == 1
    with caplog.at_level(logging.WARNING):
        logging.warning('Request error for GET %r', URL)
    assert KEY not in caplog.text and '1234567' not in caplog.text and 'api_key=***' in caplog.text


@pytest.mark.unittest
def test_a_third_party_logger_is_redacted_too(caplog):
    install_log_redaction()
    with caplog.at_level(logging.WARNING):
        logging.getLogger('urllib3.connectionpool').warning('Retrying %s', URL)
    assert KEY not in caplog.text and 'api_key=***' in caplog.text


@pytest.mark.unittest
def test_a_logged_traceback_is_redacted(caplog):
    install_log_redaction()
    with caplog.at_level(logging.ERROR):
        try:
            raise ValueError(f'failed for {URL}')
        except ValueError:
            logging.getLogger('some.job').exception('request failed')
    assert KEY not in caplog.text and 'ValueError: failed for' in caplog.text
    assert all(r.exc_info is None for r in caplog.records)


class _FailingSession:
    def __init__(self, exc=None, status=None):
        self.exc, self.status, self.calls = exc, status, 0

    def request(self, method, url, **kwargs):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        resp = requests.Response()
        resp.status_code, resp.url = self.status, url
        return resp


@pytest.mark.unittest
class TestSrequest:
    def test_a_connection_error_with_the_url_never_shows_the_key(self, caplog, monkeypatch):
        monkeypatch.setattr(S.time, 'sleep', lambda s: None)
        inner = ValueError(f"HTTPSConnectionPool(host='gelbooru.com', port=443): Max retries exceeded with url: "
                           f"/index.php?pid=0&user_id=1234567&api_key={KEY} (Caused by ResponseError('too many 429'))")
        err = requests.exceptions.RetryError(inner)
        session = _FailingSession(exc=err)
        with caplog.at_level(logging.WARNING), pytest.raises(AssertionError):
            S.srequest(session, 'GET', URL, max_retries=3, sleep_time=0)
        assert session.calls == 3
        assert KEY not in caplog.text and 'api_key=***' in caplog.text

    def test_an_http_error_is_raised_scrubbed_with_its_response(self):
        session = _FailingSession(status=403)
        with pytest.raises(requests.exceptions.HTTPError) as info:
            S.srequest(session, 'GET', URL, max_retries=1, sleep_time=0)
        err = info.value
        assert KEY not in str(err) and 'api_key=***' in str(err)
        assert err.response is not None and err.response.status_code == 403  # callers still read the status
        assert err.__cause__ is None and err.__suppress_context__

    def test_a_non_retried_request_error_is_scrubbed_too(self):
        session = _FailingSession(exc=requests.exceptions.TooManyRedirects(f'Exceeded 30 redirects: {URL}'))
        with pytest.raises(requests.exceptions.TooManyRedirects) as info:
            S.srequest(session, 'GET', URL, max_retries=2, sleep_time=0)
        assert KEY not in str(info.value)
