"""Keep credentials out of logs.

Several site jobs authenticate with query parameters (``api_key``, ``user_id``, ``login``, ...), so a request url
carries the secret, and urllib3 and requests put the whole url into their error messages. GitHub masks a secret in a
public Actions log only where the whole value appears on one line, while the rich log handler soft-wraps long lines,
so a wrapped url printed the secret in clear text (seen with Gelbooru in 2026-11 and 2026-12). Redacting the value
before it reaches any log line is the only reliable fix.

The redaction happens when a log record is created (a wrapped record factory), so it covers every logger, including
the ones of third-party libraries whose records reach the root handlers without passing the root logger's filters,
and it covers exception tracebacks too: the rich handler renders ``exc_info`` itself, so the traceback is formatted,
redacted and put into the message, and ``exc_info`` is cleared.
"""
import logging
import re
import traceback

#: Query parameters whose values are credentials or account identifiers.
SENSITIVE_PARAMS = ('api_key', 'api-key', 'apikey', 'access_token', 'token', 'password', 'passwd', 'secret',
                    'user_id', 'login', 'auth')

_PATTERN = re.compile(
    r'(?i)(?<![A-Za-z0-9_-])(' + '|'.join(re.escape(p) for p in SENSITIVE_PARAMS) + r')=([^&\s\'"<>()\[\],]+)')

#: ``scheme://userinfo@host``: everything from ``://`` to the last ``@`` before the next ``/`` or blank. Unencoded
#: proxy passwords can hold ``:``, ``@``, ``?`` or ``#``, so this errs on the side of masking too much (a url whose
#: query holds an ``@`` loses its host and query in the log) rather than leaving part of a password behind.
_USERINFO = re.compile(r'(?i)\b([a-z][a-z0-9+.-]*://)[^/\s\'"]*@')


def redact_secrets(text: str) -> str:
    """``text`` with the value of every sensitive ``name=value`` pair, and the credentials of every
    ``scheme://user:password@host`` url, replaced by ``***``."""
    if not text:
        return text
    text = _USERINFO.sub(lambda m: f'{m.group(1)}***@', text)
    return _PATTERN.sub(lambda m: f'{m.group(1)}=***', text)


def redact_record(record: logging.LogRecord) -> logging.LogRecord:
    """Redact one record in place: its message and arguments, its traceback and its stack."""
    try:
        message = record.getMessage()
    except Exception:  # a record that cannot be formatted is left to the handler to report
        return record
    if record.exc_info and record.exc_info[0] is not None:
        message = f'{message}\n{"".join(traceback.format_exception(*record.exc_info)).rstrip()}'
        record.exc_info, record.exc_text = None, None
    elif record.exc_text:
        message, record.exc_text = f'{message}\n{record.exc_text}', None
    redacted = redact_secrets(message)
    if redacted != message or record.args:
        record.msg, record.args = redacted, ()
    if record.stack_info:
        record.stack_info = redact_secrets(record.stack_info)
    return record


class SecretRedactingFilter(logging.Filter):
    """Redacts every record that passes through; for handlers or loggers that are set up outside the factory."""

    def filter(self, record: logging.LogRecord) -> bool:
        redact_record(record)
        return True


def install_log_redaction(logger: logging.Logger = None) -> None:
    """
    Redact every log record from now on, whatever logger creates it; safe to call any number of times.

    The record factory is wrapped once; the filter is also attached to ``logger`` (the root logger by default) for
    records built by hand, which skip the factory.
    """
    factory = logging.getLogRecordFactory()
    if not getattr(factory, '_redacts_secrets', False):
        def _factory(*args, **kwargs):
            return redact_record(factory(*args, **kwargs))

        _factory._redacts_secrets = True
        logging.setLogRecordFactory(_factory)
    logger = logger if logger is not None else logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in logger.filters):
        logger.addFilter(SecretRedactingFilter())
