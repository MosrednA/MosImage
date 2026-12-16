"""Export at 2x."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..jobs import jobs
from ..runtime import can_upscale
from ..schemas import JobResponse, UpscaleRequest
from ..upscale import run_upscale
from .common import job_response, parse_parameters, read_uploaded_image

router = APIRouter(prefix="/api")


@router.post("/upscale", response_model=JobResponse)
async def upscale(image: UploadFile = File(...), parameters: str = Form(...)) -> JobResponse:
    request = parse_parameters(UpscaleRequest, parameters)
    if not can_upscale():
        raise HTTPException(status_code=422, detail="Export at 2x needs an NVIDIA GPU with CUDA.")
    content = await read_uploaded_image(image)
    return job_response(jobs.submit("upscale", lambda control: run_upscale(request, content, control)))
