"""Model provider abstraction.

Three independent roles, each separately configurable:

    planner  - turns a natural-language instruction into an EditPlan
    vision   - describes images / rendered views (used by the image panel)
    recon    - image/scan -> mesh (see reconstruction/, not here)

Nothing in the application imports a concrete provider; everything goes through
`models.registry`.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional


@dataclass
class ProviderInfo:
    name: str
    kind: str
    model: Optional[str]
    available: bool
    detail: str = ""


class ModelProvider(abc.ABC):
    kind: str = "generic"

    @abc.abstractmethod
    def info(self) -> ProviderInfo: ...

    def available(self) -> bool:
        return self.info().available


class PlannerProvider(ModelProvider):
    kind = "planner"

    @abc.abstractmethod
    def complete_json(self, system: str, user: str, schema: dict,
                      timeout: float = 120.0) -> dict:
        """Return parsed JSON obeying `schema`. Raise on failure."""


class VisionProvider(ModelProvider):
    kind = "vision"

    @abc.abstractmethod
    def describe_image(self, image_path: str, prompt: str,
                       timeout: float = 120.0) -> str: ...
