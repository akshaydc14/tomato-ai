import copy
import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from jsonschema.validators import validator_for

CACHE_GUARDRAIL_VERSION = "m5-v1"
PII_TYPES = ("PHONE", "EMAIL", "AADHAAR", "PAN")

_REDACTION_PATTERNS = (
    (
        "EMAIL",
        re.compile(
            r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![A-Z0-9.-])",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+?91[\s().-]*|0[\s().-]*)?[6-9](?:[\s().-]*\d){9}(?!\w)"
        ),
    ),
    (
        "AADHAAR",
        re.compile(r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)"),
    ),
    (
        "PAN",
        re.compile(r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])", re.IGNORECASE),
    ),
)
_SCHEMA_PATTERN_KEYS = {"pattern", "format", "role", "type", "model"}


class InvalidResponseFormat(ValueError):
    pass


class StructuredOutputValidator:
    def __init__(self, response_type: str, schema: Any = None) -> None:
        self.response_type = response_type
        self.schema = schema
        self._schema_validator = None
        if response_type == "json_schema":
            from jsonschema.exceptions import SchemaError

            try:
                validator_type = validator_for(schema)
                validator_type.check_schema(schema)
                self._schema_validator = validator_type(
                    schema, format_checker=validator_type.FORMAT_CHECKER
                )
            except (SchemaError, TypeError, AttributeError) as exc:
                raise InvalidResponseFormat("Invalid JSON schema") from exc

    @classmethod
    def from_response_format(
        cls, response_format: dict[str, Any] | None
    ) -> "StructuredOutputValidator | None":
        if response_format is None:
            return None
        if not isinstance(response_format, dict):
            raise InvalidResponseFormat("response_format must be an object")
        response_type = response_format.get("type")
        if response_type == "text":
            return None
        if response_type == "json_object":
            return cls(response_type)
        if response_type != "json_schema":
            raise InvalidResponseFormat("Unsupported response_format type")
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or not isinstance(
            json_schema.get("schema"), (dict, bool)
        ):
            raise InvalidResponseFormat("json_schema.schema must be a JSON schema")
        return cls(response_type, json_schema["schema"])

    def validate_response(self, response: Any) -> bool:
        if not isinstance(response, dict):
            return False
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            return False
        for choice in choices:
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str):
                return False
            try:
                document = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                return False
            if self.response_type == "json_object" and not isinstance(document, dict):
                return False
            if self._schema_validator is not None:
                if not self._schema_validator.is_valid(document):
                    return False
        return True


@dataclass
class GuardrailMetrics:
    redaction_counts: dict[str, int] = field(
        default_factory=lambda: {pii_type: 0 for pii_type in PII_TYPES}
    )
    blocked_requests: int = 0
    validation_failures: int = 0
    repair_attempts: int = 0
    repair_successes: int = 0

    def record_redactions(self, counts: dict[str, int]) -> None:
        for pii_type in PII_TYPES:
            self.redaction_counts[pii_type] += counts.get(pii_type, 0)

    def snapshot(self) -> dict[str, Any]:
        return {
            "redactions": dict(self.redaction_counts),
            "blocked_requests": self.blocked_requests,
            "validation_failures": self.validation_failures,
            "repair_attempts": self.repair_attempts,
            "repair_successes": self.repair_successes,
        }


class Guardrails:
    def redact_text(self, text: str) -> tuple[str, dict[str, int]]:
        counts = {pii_type: 0 for pii_type in PII_TYPES}
        for pii_type, pattern in _REDACTION_PATTERNS:
            text, counts[pii_type] = pattern.subn(f"[{pii_type}]", text)
        return text, counts

    def redact_payload(self, payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
        counts = {pii_type: 0 for pii_type in PII_TYPES}

        def walk(value: Any, parent_key: str | None = None) -> Any:
            if isinstance(value, str):
                if parent_key in _SCHEMA_PATTERN_KEYS:
                    return value
                redacted, found = self.redact_text(value)
                for pii_type, count in found.items():
                    counts[pii_type] += count
                return redacted
            if isinstance(value, list):
                return [walk(item, parent_key) for item in value]
            if isinstance(value, dict):
                return {key: walk(item, str(key)) for key, item in value.items()}
            return value

        return walk(payload), counts

    def redact_response(
        self, response: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, int]]:
        sanitized = copy.deepcopy(response)
        counts = {pii_type: 0 for pii_type in PII_TYPES}
        choices = sanitized.get("choices")
        if not isinstance(choices, list):
            return sanitized, counts
        for choice in choices:
            message = choice.get("message") if isinstance(choice, dict) else None
            if not isinstance(message, dict):
                continue
            for key in ("content", "refusal"):
                value = message.get(key)
                if isinstance(value, str):
                    message[key], found = self.redact_text(value)
                    for pii_type, count in found.items():
                        counts[pii_type] += count
        return sanitized, counts

    def contains_blocked_topic(
        self, payload: dict[str, Any], blocked_topics: tuple[str, ...]
    ) -> bool:
        if not blocked_topics:
            return False
        content = " ".join(_message_texts(payload.get("messages", [])))
        normalized_content = _normalize_phrase(content)
        for topic in blocked_topics:
            normalized_topic = _normalize_phrase(topic)
            if not normalized_topic:
                continue
            phrase = re.escape(normalized_topic).replace(r"\ ", r"\s+")
            if re.search(rf"(?<!\w){phrase}(?!\w)", normalized_content):
                return True
        return False


def _message_texts(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _message_texts(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _message_texts(item)


def _normalize_phrase(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())
