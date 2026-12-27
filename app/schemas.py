from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class OpenAIModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(OpenAIModel):
    model: str | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    response_format: dict[str, Any] | None = None
    prompt_name: str | None = None
    prompt_version: int | None = Field(default=None, ge=1)
    prompt_variables: dict[str, Any] | None = None


class EvalTeamRequest(BaseModel):
    rpm: int = Field(default=60, ge=1)
    budget_inr: Decimal = Field(default=Decimal("100.00"), ge=0)
    token_budget: int = Field(default=100_000, ge=0)
    routing_policy: Literal["cheapest", "fastest", "best_quality"] = "cheapest"
    blocked_topics: list[str] = Field(default_factory=list)


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    template: str = Field(min_length=1, max_length=100_000)
    description: str | None = Field(default=None, max_length=10_000)


class PromptVersionCreateRequest(BaseModel):
    template: str = Field(min_length=1, max_length=100_000)
    description: str | None = Field(default=None, max_length=10_000)


class PromptPromotionRequest(BaseModel):
    version: int = Field(ge=1)


class EvaluationExampleInput(BaseModel):
    input_variables: dict[str, Any]
    expected_output: str = Field(min_length=1, max_length=20_000)


class EvaluationDatasetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=10_000)
    examples: list[EvaluationExampleInput] = Field(min_length=1, max_length=10_000)


class EvaluationJobCreateRequest(BaseModel):
    prompt_name: str = Field(min_length=1, max_length=100)
    prompt_versions: list[int] = Field(min_length=2, max_length=2)
    dataset_id: UUID
    models: list[str] = Field(min_length=2, max_length=2)


class ChatCompletionMessage(OpenAIModel):
    role: str
    content: Any = None
    tool_calls: list[dict[str, Any]] | None = None
    function_call: dict[str, Any] | None = None


class ChatCompletionChoice(OpenAIModel):
    index: int
    message: ChatCompletionMessage
    finish_reason: str | None = None


class ChatCompletionResponse(OpenAIModel):
    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: dict[str, int] | None = None


class ChatCompletionChunkChoice(OpenAIModel):
    index: int
    delta: dict[str, Any]
    finish_reason: str | None = None


class ChatCompletionChunk(OpenAIModel):
    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
