"""Vitrine microclimate and silica-gel candidate catalog ingestion package."""

from .contracts import (
    CandidatePairRecord,
    CatalogIngestReport,
    CatalogShardSlice,
    InspectionWindow,
    SilicaGradeSpec,
    VitrineObservation,
)
from .service import CaseCatalogService, load_silica_grade_catalog

__all__ = [
    "CandidatePairRecord",
    "CatalogIngestReport",
    "CatalogShardSlice",
    "CaseCatalogService",
    "InspectionWindow",
    "SilicaGradeSpec",
    "VitrineObservation",
    "load_silica_grade_catalog",
]
