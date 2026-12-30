import numpy as np

import sphersgeo

__all__ = ["footprint_from_wcs"]


def footprint_from_wcs(wcs, steps: int | None = None) -> sphersgeo.SphericalPolygon:
    """
    Retrieve image footprint from a world coordinate system (WCS) that has `.bounding_box` and / or `.array_shape` set.

    ```pycon
    >>> import astropy.coordinates as coord
    >>> import astropy.modeling.models as amm
    >>> import astropy.units as u
    >>> import sphersgeo
    >>> from gwcs import WCS, coordinate_frames

    >>> transform = (amm.Shift(-2048) & amm.Shift(-2048)) | (amm.Scale(0.11 / 3600.0) & amm.Scale(0.11 / 3600.0) | amm.Rotation2D(0) | amm.Pix2Sky_TAN() | amm.RotateNative2Celestial(0, 60, 180.0))
    >>> detector_frame = coordinate_frames.Frame2D(name="detector", axes_names=("x", "y"), unit=(u.pix, u.pix))
    >>> sky_frame = coordinate_frames.CelestialFrame(reference_frame=coord.ICRS(), name="icrs", unit=(u.deg, u.deg))
    >>> wcsobj = WCS([(detector_frame, transform), (sky_frame, None)])

    >>> sphersgeo.footprint_from_wcs(wcsobj)
    ValueError: Unable to infer footprint from WCS: the WCS object must have `.bounding_box` and / or `.array_shape` set to a value other than `None`.

    >>> wcsobj.bounding_box = ((-0.5, 4096 - 0.5), (-0.5, 4096 - 0.5))
    >>> sphersgeo.footprint_from_wcs(wcsobj).vertices.lonlats
    array([[3.59875051e+02, 5.99373479e+01],
           [1.24888489e-01, 5.99373480e+01],
           [1.25361893e-01, 6.00625032e+01],
           [3.59874577e+02, 6.00625031e+01]])

    >>> wcsobj.array_shape = (1000, 1000)
    >>> sphersgeo.footprint_from_wcs(wcsobj).vertices.lonlats
    array([[359.87505052,  59.9373479 ],
           [359.93604604,  59.93739149],
           [359.93598702,  59.96794701],
           [359.87493521,  59.96790336]])
    ```

    :param wcs: any WCS object that implements [`astropy.wcs.wcsapi.BaseHighLevelWCS`][]
    :type wcs: astropy.wcs.wcsapi.BaseHighLevelWCS
    :param steps: number of edges to create along each side of the footprint. Defaults to 1 edge; use higher values to capture distortion. Cannot be higher than the image pixel height or width.
    :returns: image footprint defined by the WCS
    :raises ValueError: if input WCS has neither `.bounding_box` nor `.array_shape` set
    """

    # check if input is an Astropy FITS header object
    if hasattr(wcs, "cards") or isinstance(wcs, str):
        import astropy

        wcs = astropy.wcs.WCS(wcs)

    if (bbox_attr := getattr(wcs, "bounding_box", None)) is not None:
        bbox = bbox_attr.bounding_box(order="F") if hasattr(bbox_attr, "bounding_box") else tuple(bbox_attr)

        xmin, xmax = bbox[0]
        ymin, ymax = bbox[1]
        width = xmax - xmin
        height = ymax - ymin

        if (shape := getattr(wcs, "array_shape", None)) is not None:
            # clip (intersect) the bounding box with the array shape
            # if it is available, to avoid having edge vertices outside
            # of the image footprint.
            xmin = max(xmin, -0.5)
            ymin = max(ymin, -0.5)
            xmax = min(xmax, shape[1] - 0.5)
            ymax = min(ymax, shape[0] - 0.5)
    elif (shape := getattr(wcs, "array_shape", None)) is not None:
        height, width = shape
        xmin = ymin = -0.5
        xmax = width - 0.5
        ymax = height - 0.5
    else:
        raise ValueError(
            "Unable to infer footprint from WCS: the WCS object must have "
            "`.bounding_box` and / or `.array_shape` set to a value other than `None`."
        )

    # constrain number of vertices to the maximum number of pixels on an edge
    steps = max(1, min(int(steps), int(width), int(height))) if steps is not None else 1

    # build a list of pixel indices that represent
    # equally-spaced edge vertices:
    x0 = np.repeat(xmin, steps)
    y0 = np.repeat(ymin, steps)
    x1 = np.repeat(xmax, steps)
    y1 = np.repeat(ymax, steps)
    x = np.linspace(xmin, xmax, num=steps, endpoint=False)
    y = np.linspace(ymin, ymax, num=steps, endpoint=False)

    # define each of the 4 edges of the quadrilateral
    vertices = np.concatenate(
        [
            # south edge
            np.stack([x, y0], axis=1),
            # east edge
            np.stack([x1, y], axis=1),
            # north edge
            np.stack([x1 - x + x0, y1], axis=1),
            # west edge
            np.stack([x0, y1 - y + y0], axis=1),
        ],
        axis=0,
    )

    # ensure bounding box is None because, due to rounding errors,
    # edge vertices may be outside of the bounding box, which would
    # result in `NaN` values when converting to sky coordinates
    if hasattr(wcs, "bounding_box"):
        wcs.bounding_box = None

    # convert the pixel indices into sky coordinates using the WCS
    try:
        vertex_skycoords = wcs.pixel_to_world(*vertices.T)
        xc = xmin + width / 2
        yc = ymin + height / 2
        center_skycoord = wcs.pixel_to_world(xc, yc)
        center = center_skycoord.ra.degree, center_skycoord.dec.degree
    finally:
        # restore the original bounding box if it was set, since we do not
        # want to have side effects on the WCS object passed in by the user
        if bbox_attr is not None:
            wcs.bounding_box = bbox_attr

    # pass the sky coordinates to a new polygon object as degrees
    return sphersgeo.SphericalPolygon(
        (
            np.stack([vertex_skycoords.ra.degree, vertex_skycoords.dec.degree], axis=1),
            center,
        )
    )
