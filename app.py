import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, StringConstraints
from starlette.requests import Request

from backend import ConfigurationError, run_workflow


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Self-Correcting Multi-Agent Demo")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


TopicText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=2, max_length=300),
]


class RunRequest(BaseModel):
    topic: TopicText = Field(description="Topic to explain")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"example_topic": "What is an AI agent?"},
    )


@app.post("/api/run")
def run_agents(payload: RunRequest):
    try:
        return run_workflow(payload.topic)
    except ConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TimeoutError as exc:
        logger.warning("Workflow timed out for topic=%r", payload.topic)
        raise HTTPException(
            status_code=504,
            detail="The model request timed out. Please try again.",
        ) from exc
    except Exception as exc:
        logger.exception("Workflow failed for topic=%r", payload.topic)
        raise HTTPException(
            status_code=502,
            detail="Failed to run the agent workflow.",
        ) from exc
