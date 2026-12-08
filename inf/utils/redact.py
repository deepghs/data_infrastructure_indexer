"""Keep credentials out of logs.

Several site jobs authenticate with query parameters (``api_key``, ``user_id``, ``login``, ...), so a request url
carries the secret, and urllib3 and requests put the whole url into their error messages. GitHub masks a secret in a
public Actions log only where the whole value appears on one line, while the rich log handler soft-wraps long lines,
so a wrapped url printed the secret in clear text (seen with Gelbooru in 2026-11 and 2026-12). Redacting the value
before it reaches any log line is the only reliable fix.
"""
import logging
import re

#: Query parameters whose values are credentials or account identifiers.
SENSITIVE_PARAMS = ('api_key', 'api-key', 'apikey', 'access_token', 'token', 'password', 'passwd', 'secret',
                    'user_id', 'login', 'auth')

_PATTERN = re.compile(
    r'(?i)(?<![A-Za-z0-9_-])(' + '|'.join(re.escape(p) for p in SENSITIVE_PARAMS) + r')=([^&\s\'"<>()\[\],]+)')


#: ``scheme://user:password@host``: proxy urls carry their password this way.
_USERINFO = re.compile(r'(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@\'"]+:[^/\s@\'"]+@')


def redact_secrets(text: str) -> str:
    """``text`` with the value of every sensitive ``name=value`` pair, and the credentials of every
    ``scheme://user:password@host`` url, replaced by ``***``."""
    if not text:
        return text
    text = _USERINFO.sub(lambda m: f'{m.group(1)}***@', text)
    return _PATTERN.sub(lambda m: f'{m.group(1)}=***', text)


class SecretRedactingFilter(logging.Filter):
    """Redacts sensitive ``name=value`` pairs in every record that passes through, message and arguments alike."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # a record that cannot be formatted is left to the handler to report
            return True
        redacted = redact_secrets(message)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def install_log_redaction(logger: logging.Logger = None) -> None:
    """Attach the filter to ``logger`` (the root logger by default) once; safe to call any number of times."""
    logger = logger if logger is not None else logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in logger.filters):
        logger.addFilter(SecretRedactingFilter())
