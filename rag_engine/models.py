from pydantic import BaseModel, Field


class Requirements(BaseModel):
    """Single source of truth for what a job needs."""
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years: int = 0