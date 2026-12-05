"""Pydantic models for the JSON the agent asks the LLM to return.

Validated with matching_agent.call_llm_structured(). Field names match the dict keys the
graph nodes already use, so model_dump() is a drop-in replacement for the old raw dicts.
"""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RequirementsOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    must_have_skills: list[str]
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_experience: int = Field(ge=0)

    @field_validator("must_have_skills", "nice_to_have_skills")
    @classmethod
    def _clean_skills(cls, skills: list[str]) -> list[str]:
        return [s.strip() for s in skills if s.strip()]

    @field_validator("min_years_experience", mode="before")
    @classmethod
    def _no_booleans(cls, value):
        # lax int parsing would turn true into 1; "5" -> 5 is still allowed, "3+" still fails
        if isinstance(value, bool):
            raise ValueError("must be an integer, not a boolean")
        return value


_RECOMMENDATION_ALIASES = {"no hire": "no-hire"}


class RecommendationOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    recommendation: Literal["hire", "no-hire", "hire with reservations"]
    confidence: Literal["low", "medium", "high"]
    justification: str = Field(min_length=1)

    @field_validator("recommendation", mode="before")
    @classmethod
    def _normalise_recommendation(cls, value):
        if not isinstance(value, str):
            return value
        words = re.sub(r"[\s_-]+", " ", value.strip().lower())
        return _RECOMMENDATION_ALIASES.get(words, words)

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalise_confidence(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("justification", mode="before")
    @classmethod
    def _strip_justification(cls, value):
        return value.strip() if isinstance(value, str) else value
