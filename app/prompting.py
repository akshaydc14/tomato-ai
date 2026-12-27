import math
import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import PromptVersion, RegisteredPrompt

_VARIABLE_PATTERN = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}")
_PROMPT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,99}$")


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedPrompt:
    prompt: RegisteredPrompt
    version: PromptVersion


def validate_prompt_name(name: str) -> str:
    if not _PROMPT_NAME_PATTERN.fullmatch(name):
        raise TemplateError("Prompt name must use letters, numbers, dot, dash, or underscore")
    return name


def required_template_variables(template: str) -> list[str]:
    if not isinstance(template, str) or not template.strip():
        raise TemplateError("Prompt template must not be empty")
    placeholders = list(_VARIABLE_PATTERN.finditer(template))
    remainder = _VARIABLE_PATTERN.sub("", template)
    if "{{" in remainder or "}}" in remainder:
        raise TemplateError("Prompt template contains an invalid placeholder")
    return sorted({match.group(1) for match in placeholders})


def render_template(template: str, variables: Any) -> str:
    required = required_template_variables(template)
    if not isinstance(variables, dict):
        raise TemplateError("Prompt variables must be an object")
    provided = set(variables)
    missing = set(required) - provided
    unexpected = provided - set(required)
    if missing:
        raise TemplateError("Missing required prompt variables")
    if unexpected:
        raise TemplateError("Unexpected prompt variables")

    rendered_values: dict[str, str] = {}
    for name in required:
        value = variables[name]
        if isinstance(value, str):
            rendered_values[name] = value
        elif isinstance(value, bool):
            rendered_values[name] = "true" if value else "false"
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                raise TemplateError("Prompt variables must be finite JSON scalars")
            rendered_values[name] = str(value)
        else:
            raise TemplateError("Prompt variables must be strings, numbers, or booleans")

    return _VARIABLE_PATTERN.sub(
        lambda match: rendered_values[match.group(1)], template
    )


async def resolve_prompt(
    session_factory: async_sessionmaker[AsyncSession],
    team_id: UUID,
    name: str,
    version_number: int | None = None,
) -> ResolvedPrompt | None:
    async with session_factory() as session:
        prompt = await session.scalar(
            select(RegisteredPrompt).where(
                RegisteredPrompt.team_id == team_id,
                RegisteredPrompt.name == name,
            )
        )
        if prompt is None:
            return None
        selected_version = version_number or prompt.active_version_number
        if selected_version is None:
            return None
        version = await session.scalar(
            select(PromptVersion).where(
                PromptVersion.prompt_id == prompt.id,
                PromptVersion.version_number == selected_version,
            )
        )
        if version is None:
            return None
        return ResolvedPrompt(prompt, version)
