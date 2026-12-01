"""Runtime configuration, read from the environment only."""
import os
from dataclasses import dataclass
from typing import List, Mapping, Optional


class ConfigError(RuntimeError):
    """A required setting is missing. The message names variables, never values."""


@dataclass(frozen=True)
class LlmConfig:
    base_url: str
    api_key: str
    models: List[str]
    search_url: Optional[str] = None
    search_key: Optional[str] = None


def load_llm_config(env: Optional[Mapping[str, str]] = None) -> LlmConfig:
    """Read the language model settings.

    Exactly two models are required: the matching is only accepted where two independently prompted judges
    agree, so one model (or the same model twice) would silently weaken every ``exact`` label.
    """
    env = os.environ if env is None else env
    missing = [name for name in ('MALMATCH_LLM_BASE_URL', 'MALMATCH_LLM_API_KEY', 'MALMATCH_LLM_MODELS')
               if not (env.get(name) or '').strip()]
    if missing:
        raise ConfigError(f'missing environment variables: {", ".join(missing)}')
    models = [m.strip() for m in env['MALMATCH_LLM_MODELS'].split(',') if m.strip()]
    if len(models) != 2 or models[0] == models[1]:
        raise ConfigError('MALMATCH_LLM_MODELS must name exactly two different models separated by a comma')
    return LlmConfig(
        base_url=env['MALMATCH_LLM_BASE_URL'].strip().rstrip('/'),
        api_key=env['MALMATCH_LLM_API_KEY'].strip(),
        models=models,
        search_url=(env.get('MALMATCH_SEARCH_URL') or '').strip() or None,
        search_key=(env.get('MALMATCH_SEARCH_API_KEY') or '').strip() or None,
    )
