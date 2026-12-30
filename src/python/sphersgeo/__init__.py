from typing import Any

import numpy as np

from .__core import (
    ArcString,
    GeometryCollection,
    MultiArcString,
    MultiSphericalPoint,
    MultiSphericalPolygon,
    SphericalPoint,
    SphericalPolygon,
    from_wkt,
)
from .from_wcs import footprint_from_wcs

__all__ = [
    "AnyGeometry",
    "AnyGeometryInputs",
    "ArcString",
    "ArcStringInputs",
    "GeometryCollection",
    "MultiArcString",
    "MultiArcStringInputs",
    "MultiGeometry",
    "MultiSphericalPoint",
    "MultiSphericalPointInputs",
    "MultiSphericalPolygon",
    "MultiSphericalPolygonInputs",
    "SphericalPoint",
    "SphericalPointInputs",
    "SphericalPolygon",
    "SphericalPolygonInputs",
    "footprint_from_wcs",
    "from_wkt",
]

type AnyGeometry = (
    SphericalPoint | MultiSphericalPoint | ArcString | MultiArcString | SphericalPolygon | MultiSphericalPolygon
)

type SphericalPointInputs = (
    tuple[float, float]
    | np.ndarray[tuple[2], np.dtype[np.float64]]
    | tuple[float, float, float]
    | np.ndarray[tuple[3], np.dtype[np.float64]]
    | list[float]
    | str
    | SphericalPoint
)

type MultiSphericalPointInputs = (
    list[SphericalPointInputs]
    | np.ndarray[tuple[Any, 2], np.dtype[np.float64]]
    | np.ndarray[tuple[Any, 3], np.dtype[np.float64]]
    | str
    | MultiSphericalPoint
)

type ArcStringInputs = MultiSphericalPointInputs | ArcString

type MultiArcStringInputs = list[ArcStringInputs] | str | MultiArcString

type SphericalPolygonInputs = ArcStringInputs | tuple[ArcStringInputs, SphericalPointInputs] | str | SphericalPolygon

type MultiSphericalPolygonInputs = list[SphericalPolygonInputs] | str | MultiSphericalPolygon

type AnyGeometryInputs = (
    SphericalPointInputs
    | MultiSphericalPointInputs
    | ArcStringInputs
    | MultiArcStringInputs
    | SphericalPolygonInputs
    | MultiSphericalPolygonInputs
)

type MultiGeometry = MultiSphericalPoint | MultiArcString | MultiSphericalPolygon
