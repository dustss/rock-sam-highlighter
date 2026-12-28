"""rocksam: Climbing-route extraction PoC.

Given a wall photo and a click on one hold, segment all holds
of the same color and return them as a route.
"""

from .pipeline import RockSamPipeline, PipelineConfig

__all__ = ["RockSamPipeline", "PipelineConfig"]
