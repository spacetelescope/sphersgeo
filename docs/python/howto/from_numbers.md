# How to create a geometry from numerical data.

Vertices in `sphersgeo` geometries are stored internally as
X, Y, Z points of [`std::f64`](https://doc.rust-lang.org/std/primitive.f64.html) floats
representing normalized 3-dimensional Cartesian vectors on the unit sphere.
When constructing a geometry, you must provide, for each vertex,
a pair of angular coordinates (longitude and latitude)
**OR**
a sequence of 3 Cartesian coordinates (X, Y, Z) 
**OR**
an existing [`sphersgeo.SphericalPoint`][] object.

## Points

To construct a single [`sphersgeo.SphericalPoint`][], provide either 2 or 3 floats in a list or tuple:

```pycon
>>> import sphersgeo

>>> sphersgeo.SphericalPoint((60.0, 30.0))
SphericalPoint([0.43301270189221946, 0.75, 0.49999999999999994])

>>> sphersgeo.SphericalPoint((0.0, 0.0, 1.0))
SphericalPoint([0.0, 0.0, 1.0])
```

You may also use a [`numpy.ndarray`][]:

```pycon
>>> import sphersgeo
>>> import numpy as np

>>> sphersgeo.SphericalPoint(np.array((1.0, 1.0, 0.0)))
SphericalPoint([0.7071067811865475, 0.7071067811865475, 0.0])
```

To construct a [`sphersgeo.MultiSphericalPoint`][], provide a nested list of points:

```pycon
>>> import sphersgeo

>>> sphersgeo.MultiSphericalPoint([(60.0, 30.0), (60.0, 0.0), (0.75, -0.4330127018922193, -0.5)])
MultiSphericalPoint([[0.43301270189221946, 0.75, 0.49999999999999994], [0.5000000000000001, 0.8660254037844386, 0.0], [0.75, -0.4330127018922193, -0.5]])
```

or a 2-dimensional [`numpy.ndarray`][] (either Nx2 or Nx3):

```pycon
>>> import sphersgeo
>>> import numpy as np

>>> sphersgeo.MultiSphericalPoint(np.array([(60.0, 30.0), (60.0, 0.0), (-30.0, -30.0)]))
MultiSphericalPoint([[0.43301270189221946, 0.75, 0.49999999999999994], [0.5000000000000001, 0.8660254037844386, 0.0], [0.7500000000000001, -0.4330127018922193, -0.49999999999999994]])

>>> sphersgeo.MultiSphericalPoint(np.array([(0.43301270189221946, 0.75, 0.5), (0.5, 0.8660254037844386, 0.0), (0.75, -0.4330127018922193, -0.5)]))
MultiSphericalPoint([[0.43301270189221946, 0.75, 0.5], [0.5000000000000001, 0.8660254037844387, 0.0], [0.75, -0.4330127018922193, -0.5]])
```

or even a list of existing [`sphersgeo.SphericalPoint`][]s:

```pycon
>>> import sphersgeo

>>> MultiSphericalPoint([sphersgeo.SphericalPoint((60.0, 30.0)), sphersgeo.SphericalPoint((60.0, 0.0)), sphersgeo.SphericalPoint((0.75, -0.4330127018922193, -0.5))])
MultiSphericalPoint([[0.43301270189221946, 0.75, 0.49999999999999994], [0.5000000000000001, 0.8660254037844386, 0.0], [0.7500000000000001, -0.4330127018922193, -0.49999999999999994]])
```

## Arc Strings

A [`sphersgeo.ArcString`][] is simply a [`sphersgeo.MultiSphericalPoint`][] connected in a string of arcs between the vertices.
Thus, any input that creates a [`sphersgeo.MultiSphericalPoint`][] will also work to create an [`sphersgeo.ArcString`][].

```pycon
>>> import sphersgeo

>>> sphersgeo.ArcString([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
ArcString([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], closed=False)
```

To treat the arcstring as **closed**
(the last and first points are also connected),
either set `closed=True` or simply repeat the first point:

```pycon
>>> import sphersgeo

>>> a = sphersgeo.ArcString([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)])
>>> a.closed
False

>>> a = sphersgeo.ArcString([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)], closed=True)
>>> a.closed
True

>>> a = sphersgeo.ArcString([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0)])
>>> a.closed
True
```

## Polygons

A [`sphersgeo.SphericalPolygon`][] is comprised of a **counterclockwise** exterior boundary **closed** arcstring that **must not cross itself**.

```pycon
>>> import sphersgeo

>>> sphersgeo.SphericalPolygon(sphersgeo.ArcString([(60.0, 0.0), (60.0, 30.0), (-30.0, -30.0)]))
SphericalPolygon(ArcString([[0.5000000000000001, 0.8660254037844386, 0.0], [0.43301270189221946, 0.75, 0.49999999999999994], [0.7500000000000001, -0.4330127018922193, -0.49999999999999994]]))
```

As before, any input that would create an [`sphersgeo.ArcString`][] or [`sphersgeo.MultiSphericalPoint`][] will create a [`sphersgeo.SphericalPolygon`][],
with the caveat that the constructor will raise an error if the boundary arcstring crosses itself.

```pycon
>>> import sphersgeo

>>> sphersgeo.SphericalPolygon([(0.43301270189221946, 0.75, 0.5), (0.5, 0.8660254037844386, 0.0), (0.75, -0.4330127018922193, -0.5)])
SphericalPolygon(ArcString([[0.43301270189221946, 0.75, 0.5], [0.5000000000000001, 0.8660254037844387, 0.0], [0.75, -0.4330127018922193, -0.5]]))
```
