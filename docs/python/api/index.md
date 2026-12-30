# `sphersgeo` Python API

## Geometries

The `sphersgeo` Python module provides the following geometry classes:

* [`sphersgeo.SphericalPoint`][]
* [`sphersgeo.ArcString`][]
* [`sphersgeo.SphericalPolygon`][]
* [`sphersgeo.MultiSphericalPoint`][]
* [`sphersgeo.MultiArcString`][]
* [`sphersgeo.MultiSphericalPolygon`][]

## Well-Known Text (WKT)

If you have a well-known text (WKT) string, you can turn it into a geometry
with [`sphersgeo.from_wkt`][]:

::: sphersgeo.from_wkt

## Geometry Inputs

::: sphersgeo.SphericalPointInputs
::: sphersgeo.MultiSphericalPointInputs
::: sphersgeo.ArcStringInputs
::: sphersgeo.MultiArcStringInputs
::: sphersgeo.SphericalPolygonInputs
::: sphersgeo.MultiSphericalPolygonInputs

## Geometry Collection

::: sphersgeo.AnyGeometry
::: sphersgeo.GeometryCollection
