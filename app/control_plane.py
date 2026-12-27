from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.api_auth import authenticate_request, control_plane_error
from app.evaluation import summarize_evaluation_results
from app.models import (
    EvaluationDataset,
    EvaluationExample,
    EvaluationJob,
    EvaluationResult,
    PromptPromotion,
    PromptVersion,
    RegisteredPrompt,
)
from app.prompting import (
    TemplateError,
    required_template_variables,
    render_template,
    validate_prompt_name,
)
from app.schemas import (
    EvaluationDatasetCreateRequest,
    EvaluationJobCreateRequest,
    PromptCreateRequest,
    PromptPromotionRequest,
    PromptVersionCreateRequest,
)


def register_control_plane_routes(app: FastAPI) -> None:
    @app.post("/api/prompts", status_code=201)
    async def create_prompt(payload: PromptCreateRequest, request: Request) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        try:
            name = validate_prompt_name(payload.name)
            required = required_template_variables(payload.template)
        except TemplateError as exc:
            return control_plane_error(400, "invalid_prompt_template", str(exc))

        prompt_id = uuid4()
        version_id = uuid4()
        now = datetime.now(timezone.utc)
        try:
            async with request.app.state.session_factory() as session:
                async with session.begin():
                    prompt = RegisteredPrompt(
                        id=prompt_id,
                        team_id=auth.team_id,
                        name=name,
                        description=payload.description,
                        active_version_number=1,
                    )
                    session.add(prompt)
                    session.add(
                        PromptVersion(
                            id=version_id,
                            prompt_id=prompt_id,
                            version_number=1,
                            template=payload.template,
                            required_variables=required,
                            description=payload.description,
                            created_by_api_key_id=auth.api_key_id,
                            created_at=now,
                        )
                    )
        except IntegrityError:
            return control_plane_error(409, "prompt_already_exists", "Prompt name is already in use")
        return JSONResponse(
            status_code=201,
            content={
                "id": str(prompt_id),
                "name": name,
                "active_version": 1,
                "version": _version_response(
                    version_id, 1, payload.template, required, payload.description, now
                ),
            },
        )

    @app.get("/api/prompts")
    async def list_prompts(request: Request) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            prompts = list(
                await session.scalars(
                    select(RegisteredPrompt)
                    .where(RegisteredPrompt.team_id == auth.team_id)
                    .order_by(RegisteredPrompt.name)
                )
            )
            versions = list(
                await session.scalars(
                    select(PromptVersion)
                    .join(RegisteredPrompt)
                    .where(RegisteredPrompt.team_id == auth.team_id)
                    .order_by(PromptVersion.version_number)
                )
            )
        version_by_pair = {
            (version.prompt_id, version.version_number): version for version in versions
        }
        return JSONResponse(
            content={
                "prompts": [
                    {
                        "id": str(prompt.id),
                        "name": prompt.name,
                        "description": prompt.description,
                        "active_version": prompt.active_version_number,
                        "active": (
                            _version_response(
                                version.id,
                                version.version_number,
                                version.template,
                                version.required_variables,
                                version.description,
                                version.created_at,
                            )
                            if prompt.active_version_number is not None
                            and (
                                version := version_by_pair.get(
                                    (prompt.id, prompt.active_version_number)
                                )
                            )
                            is not None
                            else None
                        ),
                    }
                    for prompt in prompts
                ]
            }
        )

    @app.get("/api/prompts/{name}")
    async def get_prompt(name: str, request: Request) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            prompt = await session.scalar(
                select(RegisteredPrompt).where(
                    RegisteredPrompt.team_id == auth.team_id,
                    RegisteredPrompt.name == name,
                )
            )
            version = None
            if prompt is not None and prompt.active_version_number is not None:
                version = await session.scalar(
                    select(PromptVersion).where(
                        PromptVersion.prompt_id == prompt.id,
                        PromptVersion.version_number == prompt.active_version_number,
                    )
                )
        if prompt is None:
            return control_plane_error(404, "prompt_not_found", "Prompt was not found")
        return JSONResponse(
            content={
                "id": str(prompt.id),
                "name": prompt.name,
                "description": prompt.description,
                "active_version": prompt.active_version_number,
                "version": (
                    _version_response(
                        version.id,
                        version.version_number,
                        version.template,
                        version.required_variables,
                        version.description,
                        version.created_at,
                    )
                    if version is not None
                    else None
                ),
            }
        )

    @app.post("/api/prompts/{name}/versions", status_code=201)
    async def add_prompt_version(
        name: str, payload: PromptVersionCreateRequest, request: Request
    ) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        try:
            required = required_template_variables(payload.template)
        except TemplateError as exc:
            return control_plane_error(400, "invalid_prompt_template", str(exc))

        try:
            async with request.app.state.session_factory() as session:
                async with session.begin():
                    prompt = await session.scalar(
                        select(RegisteredPrompt)
                        .where(
                            RegisteredPrompt.team_id == auth.team_id,
                            RegisteredPrompt.name == name,
                        )
                        .with_for_update()
                    )
                    if prompt is None:
                        return control_plane_error(
                            404, "prompt_not_found", "Prompt was not found"
                        )
                    latest = await session.scalar(
                        select(func.max(PromptVersion.version_number)).where(
                            PromptVersion.prompt_id == prompt.id
                        )
                    )
                    version = PromptVersion(
                        prompt_id=prompt.id,
                        version_number=(latest or 0) + 1,
                        template=payload.template,
                        required_variables=required,
                        description=payload.description,
                        created_by_api_key_id=auth.api_key_id,
                    )
                    session.add(version)
                    await session.flush()
                    response = _version_response(
                        version.id,
                        version.version_number,
                        version.template,
                        version.required_variables,
                        version.description,
                        version.created_at,
                    )
        except IntegrityError:
            return control_plane_error(409, "prompt_version_conflict", "Could not create prompt version")
        return JSONResponse(status_code=201, content=response)

    @app.get("/api/prompts/{name}/versions")
    async def list_prompt_versions(name: str, request: Request) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            prompt = await session.scalar(
                select(RegisteredPrompt).where(
                    RegisteredPrompt.team_id == auth.team_id,
                    RegisteredPrompt.name == name,
                )
            )
            if prompt is None:
                return control_plane_error(
                    404, "prompt_not_found", "Prompt was not found"
                )
            versions = list(
                await session.scalars(
                    select(PromptVersion)
                    .where(PromptVersion.prompt_id == prompt.id)
                    .order_by(PromptVersion.version_number)
                )
            )
        return JSONResponse(
            content={
                "prompt": name,
                "active_version": prompt.active_version_number,
                "versions": [
                    {
                        **_version_response(
                            version.id,
                            version.version_number,
                            version.template,
                            version.required_variables,
                            version.description,
                            version.created_at,
                        ),
                        "active": version.version_number
                        == prompt.active_version_number,
                    }
                    for version in versions
                ],
            }
        )

    @app.post("/api/prompts/{name}/promote")
    async def promote_prompt_version(
        name: str, payload: PromptPromotionRequest, request: Request
    ) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            async with session.begin():
                prompt = await session.scalar(
                    select(RegisteredPrompt)
                    .where(
                        RegisteredPrompt.team_id == auth.team_id,
                        RegisteredPrompt.name == name,
                    )
                    .with_for_update()
                )
                if prompt is None:
                    return control_plane_error(
                        404, "prompt_not_found", "Prompt was not found"
                    )
                version = await session.scalar(
                    select(PromptVersion).where(
                        PromptVersion.prompt_id == prompt.id,
                        PromptVersion.version_number == payload.version,
                    )
                )
                if version is None:
                    return control_plane_error(
                        404, "prompt_version_not_found", "Prompt version was not found"
                    )
                evaluated = await session.scalar(
                    select(EvaluationResult.id)
                    .join(EvaluationJob, EvaluationResult.job_id == EvaluationJob.id)
                    .where(
                        EvaluationJob.team_id == auth.team_id,
                        EvaluationJob.status == "completed",
                        EvaluationResult.prompt_version_id == version.id,
                    )
                    .limit(1)
                )
                if evaluated is None:
                    return control_plane_error(
                        409,
                        "prompt_version_not_evaluated",
                        "Prompt version must complete an evaluation before promotion",
                    )
                previous = prompt.active_version_number
                prompt.active_version_number = version.version_number
                session.add(
                    PromptPromotion(
                        team_id=auth.team_id,
                        prompt_id=prompt.id,
                        version_number=version.version_number,
                        previous_version_number=previous,
                        promoted_by_api_key_id=auth.api_key_id,
                    )
                )
        return JSONResponse(
            content={
                "prompt": name,
                "active_version": payload.version,
                "previous_version": previous,
            }
        )

    @app.get("/api/prompts/{name}/promotions")
    async def list_prompt_promotions(name: str, request: Request) -> JSONResponse:
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            prompt = await session.scalar(
                select(RegisteredPrompt).where(
                    RegisteredPrompt.team_id == auth.team_id,
                    RegisteredPrompt.name == name,
                )
            )
            if prompt is None:
                return control_plane_error(
                    404, "prompt_not_found", "Prompt was not found"
                )
            promotions = list(
                await session.scalars(
                    select(PromptPromotion)
                    .where(PromptPromotion.prompt_id == prompt.id)
                    .order_by(PromptPromotion.promoted_at)
                )
            )
        return JSONResponse(
            content={
                "promotions": [
                    {
                        "version": row.version_number,
                        "previous_version": row.previous_version_number,
                        "promoted_at": row.promoted_at.isoformat(),
                    }
                    for row in promotions
                ]
            }
        )

    @app.post("/api/eval/datasets", status_code=201)
    async def create_evaluation_dataset(
        payload: EvaluationDatasetCreateRequest, request: Request
    ) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        dataset_id = uuid4()
        try:
            async with request.app.state.session_factory() as session:
                async with session.begin():
                    dataset = EvaluationDataset(
                        id=dataset_id,
                        team_id=auth.team_id,
                        name=payload.name,
                        description=payload.description,
                        created_by_api_key_id=auth.api_key_id,
                    )
                    session.add(dataset)
                    await session.flush()
                    session.add_all(
                        [
                            EvaluationExample(
                                dataset_id=dataset_id,
                                position=position,
                                input_variables=example.input_variables,
                                expected_output=example.expected_output,
                            )
                            for position, example in enumerate(payload.examples)
                        ]
                    )
        except IntegrityError:
            return control_plane_error(
                409, "dataset_already_exists", "Dataset name is already in use"
            )
        return JSONResponse(
            status_code=201,
            content={
                "id": str(dataset_id),
                "name": payload.name,
                "example_count": len(payload.examples),
            },
        )

    @app.get("/api/eval/datasets")
    async def list_evaluation_datasets(request: Request) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            datasets = list(
                await session.scalars(
                    select(EvaluationDataset)
                    .where(EvaluationDataset.team_id == auth.team_id)
                    .order_by(EvaluationDataset.created_at)
                )
            )
            counts = dict(
                (
                    dataset_id,
                    count,
                )
                for dataset_id, count in (
                    await session.execute(
                        select(
                            EvaluationExample.dataset_id,
                            func.count(EvaluationExample.id),
                        )
                        .join(
                            EvaluationDataset,
                            EvaluationDataset.id == EvaluationExample.dataset_id,
                        )
                        .where(EvaluationDataset.team_id == auth.team_id)
                        .group_by(EvaluationExample.dataset_id)
                    )
                ).all()
            )
        return JSONResponse(
            content={
                "datasets": [
                    {
                        "id": str(dataset.id),
                        "name": dataset.name,
                        "description": dataset.description,
                        "example_count": counts.get(dataset.id, 0),
                    }
                    for dataset in datasets
                ]
            }
        )

    @app.get("/api/eval/datasets/{dataset_id}")
    async def get_evaluation_dataset(dataset_id: UUID, request: Request) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            dataset = await session.scalar(
                select(EvaluationDataset).where(
                    EvaluationDataset.id == dataset_id,
                    EvaluationDataset.team_id == auth.team_id,
                )
            )
            examples = (
                list(
                    await session.scalars(
                        select(EvaluationExample)
                        .where(EvaluationExample.dataset_id == dataset_id)
                        .order_by(EvaluationExample.position)
                    )
                )
                if dataset is not None
                else []
            )
        if dataset is None:
            return control_plane_error(
                404, "dataset_not_found", "Dataset was not found"
            )
        return JSONResponse(
            content={
                "id": str(dataset.id),
                "name": dataset.name,
                "description": dataset.description,
                "examples": [
                    {
                        "input_variables": example.input_variables,
                        "expected_output": example.expected_output,
                    }
                    for example in examples
                ],
            }
        )

    @app.get("/api/eval/models")
    async def list_evaluation_models(request: Request) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        del auth
        catalog = request.app.state.model_catalog
        return JSONResponse(
            content={
                "models": [
                    {
                        "id": model.model_id,
                        "provider": model.provider,
                        "supports_tools": model.supports_tools,
                        "supports_streaming": model.supports_streaming,
                    }
                    for model in catalog.models
                ]
            }
        )

    @app.post("/api/eval/jobs", status_code=202)
    async def create_evaluation_job(
        payload: EvaluationJobCreateRequest, request: Request
    ) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        if len(set(payload.prompt_versions)) != 2 or len(set(payload.models)) != 2:
            return control_plane_error(
                400, "invalid_evaluation_matrix", "Select two distinct prompt versions and models"
            )
        if any(model not in request.app.state.model_catalog.by_model_id for model in payload.models):
            return control_plane_error(
                400, "unknown_model", "Evaluation models must be registered"
            )

        async with request.app.state.session_factory() as session:
            prompt = await session.scalar(
                select(RegisteredPrompt).where(
                    RegisteredPrompt.team_id == auth.team_id,
                    RegisteredPrompt.name == payload.prompt_name,
                )
            )
            dataset = await session.scalar(
                select(EvaluationDataset).where(
                    EvaluationDataset.id == payload.dataset_id,
                    EvaluationDataset.team_id == auth.team_id,
                )
            )
            if prompt is None:
                return control_plane_error(
                    404, "prompt_not_found", "Prompt was not found"
                )
            if dataset is None:
                return control_plane_error(
                    404, "dataset_not_found", "Dataset was not found"
                )
            versions = list(
                await session.scalars(
                    select(PromptVersion).where(
                        PromptVersion.prompt_id == prompt.id,
                        PromptVersion.version_number.in_(payload.prompt_versions),
                    )
                )
            )
            examples = list(
                await session.scalars(
                    select(EvaluationExample)
                    .where(EvaluationExample.dataset_id == dataset.id)
                    .order_by(EvaluationExample.position)
                )
            )
        if len(versions) != 2:
            return control_plane_error(
                404, "prompt_version_not_found", "One or more prompt versions were not found"
            )
        if not examples:
            return control_plane_error(
                400, "empty_dataset", "Evaluation dataset must contain examples"
            )
        try:
            for version in versions:
                for example in examples:
                    render_template(version.template, example.input_variables)
        except TemplateError as exc:
            return control_plane_error(
                400, "dataset_prompt_variables_invalid", str(exc)
            )

        job_id = uuid4()
        async with request.app.state.session_factory() as session:
            session.add(
                EvaluationJob(
                    id=job_id,
                    team_id=auth.team_id,
                    dataset_id=dataset.id,
                    created_by_api_key_id=auth.api_key_id,
                    prompt_version_ids=[str(version.id) for version in versions],
                    model_ids=payload.models,
                    status="queued",
                )
            )
            await session.commit()
        request.app.state.evaluation_worker.enqueue(job_id)
        return JSONResponse(
            status_code=202, content={"id": str(job_id), "status": "queued"}
        )

    @app.get("/api/eval/jobs")
    async def list_evaluation_jobs(request: Request) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            jobs = list(
                await session.scalars(
                    select(EvaluationJob)
                    .where(EvaluationJob.team_id == auth.team_id)
                    .order_by(EvaluationJob.created_at.desc())
                )
            )
        return JSONResponse(
            content={
                "jobs": [
                    {
                        "id": str(job.id),
                        "status": job.status,
                        "error_code": job.error_code,
                        "created_at": job.created_at.isoformat(),
                    }
                    for job in jobs
                ]
            }
        )

    @app.get("/api/eval/jobs/{job_id}")
    async def get_evaluation_job(job_id: UUID, request: Request) -> JSONResponse:
        disabled = _evaluation_disabled(request)
        if disabled is not None:
            return disabled
        auth = await authenticate_request(request)
        if isinstance(auth, JSONResponse):
            return auth
        async with request.app.state.session_factory() as session:
            job = await session.scalar(
                select(EvaluationJob).where(
                    EvaluationJob.id == job_id,
                    EvaluationJob.team_id == auth.team_id,
                )
            )
            if job is None:
                return control_plane_error(
                    404, "evaluation_job_not_found", "Evaluation job was not found"
                )
            results = list(
                await session.scalars(
                    select(EvaluationResult)
                    .where(EvaluationResult.job_id == job.id)
                    .order_by(
                        EvaluationResult.prompt_version_id,
                        EvaluationResult.model_id,
                        EvaluationResult.created_at,
                    )
                )
            )
            version_rows = list(
                await session.scalars(
                    select(PromptVersion).where(
                        PromptVersion.id.in_(
                            [UUID(value) for value in job.prompt_version_ids]
                        )
                    )
                )
            )
        version_numbers = {version.id: version.version_number for version in version_rows}
        return JSONResponse(
            content={
                "id": str(job.id),
                "status": job.status,
                "error_code": job.error_code,
                "created_at": job.created_at.isoformat(),
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "finished_at": job.finished_at.isoformat() if job.finished_at else None,
                "successful_count": sum(
                    1 for result in results if result.error_code is None
                ),
                "failed_count": sum(
                    1 for result in results if result.error_code is not None
                ),
                "metrics": summarize_evaluation_results(results, version_numbers),
                "results": [_result_response(row, version_numbers) for row in results],
            }
        )


def _evaluation_disabled(request: Request) -> JSONResponse | None:
    if not request.app.state.settings.gateway_eval_enabled:
        return control_plane_error(404, "not_found", "Not Found")
    return None


def _version_response(
    version_id: UUID,
    number: int,
    template: str,
    required: list[str],
    description: str | None,
    created_at: datetime | None,
) -> dict[str, Any]:
    return {
        "id": str(version_id),
        "version": number,
        "template": template,
        "required_variables": required,
        "description": description,
        "created_at": created_at.isoformat() if created_at else None,
    }


def _result_response(
    result: EvaluationResult, version_numbers: dict[UUID, int]
) -> dict[str, Any]:
    return {
        "prompt_version": version_numbers.get(result.prompt_version_id),
        "model": result.model_id,
        "provider": result.provider,
        "example_id": str(result.example_id),
        "expected_output": result.expected_output,
        "actual_output": result.actual_output,
        "correct": result.is_correct,
        "latency_ms": float(result.latency_ms) if result.latency_ms is not None else None,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "cost_inr": str(result.cost_inr) if result.cost_inr is not None else None,
        "error_code": result.error_code,
    }
