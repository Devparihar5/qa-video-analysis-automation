"""Pydantic models for structured responses."""
from pydantic import BaseModel, Field


class FrameValidationResponse(BaseModel):
    """Response from video frame validation."""
    progress: bool = Field(description="Whether frame shows progress toward step")
    done: bool = Field(description="Whether step is fully completed in frame")
    reason: str = Field(description="Explanation of the assessment")


class TestConsistencyResponse(BaseModel):
    """Response from test result consistency check."""
    consistent: bool = Field(description="Whether test result is consistent with step")
    reason: str = Field(description="Explanation of consistency check")


class FinalDecision(BaseModel):
    """Final verdict on step execution."""
    final: str = Field(description="'ok' or 'deviation'")
    reason: str = Field(description="Detailed explanation of verdict")
