from pydantic import BaseModel, Field


class Requirements(BaseModel):
    """Single source of truth for what a job needs."""
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years: int = 0

    @classmethod
    def from_agent_dict(cls, data: dict | None) -> "Requirements":
        """Convert the LLM-extracted dict (min_years_experience) into this model."""
        data = data or {}
        raw_years = data.get("min_years_experience", 0)
        try:
            min_years = int(raw_years or 0)
        except (TypeError, ValueError):
            print(f"[Requirements] Could not read min_years_experience={raw_years!r}, using 0")
            min_years = 0
        return cls(
            must_have_skills=data.get("must_have_skills") or [],
            nice_to_have_skills=data.get("nice_to_have_skills") or [],
            min_years=min_years,
        )