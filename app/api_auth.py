from fastapi import Request
from fastapi.responses import JSONResponse

from app.auth import TeamAuthContext, resolve_api_key


async def authenticate_request(
    request: Request,
) -> TeamAuthContext | JSONResponse:
    authorization = request.headers.get("authorization", "")
    auth_parts = authorization.split(None, 1)
    if (
        len(auth_parts) != 2
        or auth_parts[0].lower() != "bearer"
        or not auth_parts[1].strip()
    ):
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "message": "Invalid or missing API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    context = await resolve_api_key(
        request.app.state.session_factory, auth_parts[1].strip()
    )
    if context is None:
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "message": "Invalid or inactive API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.team_context = context
    return context


def control_plane_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )
