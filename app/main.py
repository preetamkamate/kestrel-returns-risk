"""FastAPI application entrypoint serving both API endpoints and the enterprise Web UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router as api_router

APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Kestrel Home — Pre-Dispatch Returns Risk System",
    description=(
        "Chronologically validated ML prediction API and D2C Operations Dashboard "
        "for pre-dispatch return risk scoring and policy-aware intervention."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
app.include_router(api_router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clean structured JSON errors for invalid or missing request fields."""
    errors = [
        {
            "field": ".".join(str(loc) for loc in err.get("loc", []) if loc != "body"),
            "message": err.get("msg", "Invalid value"),
            "type": err.get("type", "validation_error"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "message": "Invalid or missing order fields.",
            "details": errors,
        },
    )


@app.get("/", response_class=HTMLResponse)
def serve_dashboard(request: Request) -> HTMLResponse:
    """Serve the Kestrel Home D2C Operations Web UI directly from FastAPI."""
    return templates.TemplateResponse(request, "index.html")
