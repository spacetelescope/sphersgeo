# How to create a geometry from a well-known text (WKT) string.

[Well-known text (WKT) representation of geometry](https://en.wikipedia.org/wiki/Well-known_text_representation_of_geometry),
for instance `POINT (0 90)`, allows geometry to be serialized into a text string.

We can convert WKT strings into `sphersgeo` geometry objects by using the [`sphersgeo.from_wkt`][] function:

```pycon
>>> import sphersgeo

>>> sphersgeo.from_wkt("POINT (0 90)")
SphericalPoint([6.123233995736766e-17, 0.0, 1.0])

>>> sphersgeo.from_wkt("LINESTRING (0 90, 0 -90, 45 0, 315 0, 0 90)")
ArcString([[6.123233995736766e-17, 0.0, 1.0], [6.123233995736766e-17, 0.0, -1.0], [0.7071067811865476, 0.7071067811865475, 0.0], [0.7071067811865474, -0.7071067811865477, 0.0]])

>>> sphersgeo.from_wkt("MULTIPOINT (20.0 5.0, 25.0 5.0, 25.0 10.0, 20.0 10.0)")
MultiSphericalPoint([[0.9361168066628592, 0.34071865342161006, 0.08715574274765817], [0.9028590122851735, 0.4210100716628344, 0.08715574274765817], [0.89253893528903, 0.41619774072678345, 0.17364817766693036], [0.9254165783983234, 0.33682408883346515, 0.17364817766693033]])

>>> sphersgeo.from_wkt("POLYGON ((90 0, 0 45, 0 -45))")
SphericalPolygon(ArcString([[6.123233995736766e-17, 1.0, 0.0], [0.7071067811865476, 0.0, 0.7071067811865475], [0.7071067811865476, 0.0, -0.7071067811865475]]))

>>> sphersgeo.from_wkt("POLYGON Z ((0 0 1, 1 1 0, 0 0 -1, 1 -1 0))")
SphericalPolygon(ArcString([[0.0, 0.0, 1.0], [0.7071067811865475, 0.7071067811865475, 0.0], [0.0, 0.0, -1.0], [0.7071067811865475, -0.7071067811865475, 0.0]]))
```
