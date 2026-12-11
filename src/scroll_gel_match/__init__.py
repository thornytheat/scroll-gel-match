"""scroll_gel_match: Museum scroll and rubbing vitrine silica-gel grade matching engine."""

from .pipeline import GalleryMatchPipeline, RankBatchRequest, RankBatchOutcome

__version__ = "0.1.0"

__all__ = [
    "GalleryMatchPipeline",
    "RankBatchOutcome",
    "RankBatchRequest",
    "__version__",
]
