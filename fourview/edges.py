"""Planar features recovered from calibrated images of rigid objects.

A dark closed edge is a candidate opening, not evidence of a particular
internal passage. All 3-D coordinates are in mm in the board frame.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .markers import Camera, principal


@dataclass
class Rim:
    image: int
    axis: int
    sign: int
    polygon: np.ndarray
    rectangular: bool
    quality: float

    def lift(self, cam, depth):
        return intersect(cam, self.polygon, self.axis, depth)


def intersect(cam, uv, axis, level):
    """Backproject image points onto a plane in the calibrated board frame."""
    xy = (uv - principal(cam.shape)) / cam.f
    rays = np.column_stack([xy, np.ones(len(xy))]) @ cam.R
    return cam.eye + rays * ((level - cam.eye[axis]) / rays[:, axis, None])


def outlines(rgb, mask):
    """Follow dark level sets across exposures, retaining the best edge per region."""
    x, y, w, h = cv.boundingRect(mask)
    roi = np.s_[y : y + h, x : x + w]
    fg = mask[roi].astype("uint8")
    gray = cv.cvtColor(rgb[roi], cv.COLOR_RGB2GRAY)
    smooth = cv.GaussianBlur(gray, (5, 5), 1.1)
    dist = cv.distanceTransform(np.pad(fg, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    area = fg.sum()
    candidates = []
    for threshold in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 26, 32, 40, 52, 64, 80, 96, 112, 128):
        binary = cv.morphologyEx(
            (smooth <= threshold).astype("uint8") * fg, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)
        )
        for ct in cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            a = cv.contourArea(ct)
            if not area * 0.001 < a < area * 0.6:
                continue
            center, size, angle = cv.minAreaRect(ct)
            if min(size) < max(9, 0.01 * max(w, h)) or min(size) < 0.17 * max(size):
                continue
            xx, yy = ct[:, 0].T
            if np.quantile(dist[yy, xx], 0.02) < max(2.5, 0.045 * min(size)):
                continue
            hull = cv.convexHull(ct)
            solidity = a / cv.contourArea(hull)
            fill = a / np.prod(size)
            if solidity < 0.91 or fill < 0.5:
                continue
            rect = fill > 0.85
            poly = cv.approxPolyDP(hull, max(1.2, 0.065 * min(size)), True)[:, 0]
            if not rect and (solidity < 0.95 or not 4 <= len(poly) <= 8):
                continue
            # Check that there is contrast around the rim, rather than a
            # gradient crossing a large dark face or a single highlight.
            radius = max(2, round(0.1 * min(size)))
            m = cv.drawContours(np.zeros_like(fg), [ct], 0, 1, -1)
            k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
            outside = (cv.dilate(m, k) > 0) & (m == 0) & (fg > 0)
            inside = cv.erode(m, k) > 0
            if not inside.any() or not outside.any():
                continue
            background = float(np.median(smooth[outside]))
            shade = float(np.median(smooth[inside]))
            if background - shade < 2 or (shade + 1) / (background + 1) > 0.68:
                continue
            score = float(
                solidity + min(fill, 0.94) * rect + 0.05 * np.log((background + 1) / (shade + 1))
            )
            if rect:
                poly = cv.boxPoints((center, size, angle))
            candidates.append((score, np.asarray(center), size, rect, poly.astype(float) + [x, y]))
    selected = []
    for score, c, size, rect, poly in sorted(candidates, key=lambda t: -t[0]):
        if any(
            cv.pointPolygonTest(p.astype("f"), tuple(c + [x, y]), True) > -2 for p, _, _ in selected
        ):
            continue
        selected.append((poly, rect, score))
    return selected


def detect(cameras, views, center):
    result = []
    for i, (cam, (rgb, mask)) in enumerate(zip(cameras, views, strict=True)):
        direction = cam.eye - center
        axis = int(np.abs(direction).argmax())
        if abs(direction[axis]) < 0.87 * np.linalg.norm(direction):
            continue
        sign = int(np.sign(direction[axis]))
        for p, rect, q in outlines(rgb, mask):
            result.append(Rim(i, axis, sign, p, bool(rect), q))
    return result


@dataclass
class Frame:
    """Object coordinates: transverse, distance from face, height."""

    origin: np.ndarray
    basis: np.ndarray
    size: np.ndarray

    def world(self, u, v, z):
        return np.stack(np.broadcast_arrays(u, v, z), axis=-1) @ self.basis + self.origin

    def local(self, points):
        return (points - self.origin) @ self.basis.T

    @classmethod
    def for_face(cls, mesh, axis, sign):
        v = -sign * np.eye(3)[axis]
        z = np.array([0, 0, 1])
        basis = np.stack([np.cross(v, z), v, z])
        size = abs(basis) @ mesh.extents
        org = mesh.bounds.mean(0) - size[1] / 2 * v
        org[2] = mesh.bounds[0, 2]
        return cls(org, basis, size)


@dataclass
class Photo:
    index: int
    camera: Camera
    frame: Frame
    gray: np.ndarray
    mask: np.ndarray

    @property
    def eye(self):
        return self.frame.local(self.camera.eye)

    def sample(self, u, v, z, *, mask=False):
        q = self.camera.project(self.frame.world(u, v, z)).astype("f")
        return cv.remap(
            self.mask if mask else self.gray, q, None, cv.INTER_LINEAR, borderValue=0 if mask else 255
        )

    def face(self, v, z, *, mask=False):
        w = self.frame.size[0]
        return self.sample(np.linspace(-w, w, 480)[None, :], v, z[:, None], mask=mask)


def scan_extent(a):
    """Return extent of each scanline containing foreground."""
    return np.argmax(a, axis=1), a.shape[1] - 1 - np.argmax(a[:, ::-1], axis=1)


def face_width(photo, v, z):
    a = photo.face(v, z, mask=True) > 127
    good = a.any(1)
    if not np.any(good):
        return 0.0
    l, r = scan_extent(a[good])
    return np.median(r - l + 1) * photo.frame.size[0] / 240


def profile(photo, z, v):
    """Locate the two vertical creases of a planar strip inside its silhouette."""
    w = photo.frame.size[0]
    mask = photo.face(v, z, mask=True) > 127
    im = photo.face(v, z)
    valid = mask.any(1)
    if valid.sum() < len(z) * 0.65:
        return None
    l, r = scan_extent(mask[valid])
    # Normalise the image rows by their silhouette, suppress specular points.
    ix = np.linspace(0, 1, 201)
    rows = (l[:, None] + (r - l)[:, None] * ix).round().astype(int)
    signal = np.log(1.0 + np.take_along_axis(im[valid], rows, axis=1))
    curve = np.median(signal, axis=0)
    smooth = cv.GaussianBlur(curve[None].astype("f"), (11, 1), 2)[0]
    gradient = np.gradient(smooth)
    a, b = np.split(gradient[9:191], 2)
    left = int(abs(a).argmax() + 9)
    right = int(abs(b).argmax() + 100)
    if right - left < 14 or abs(left + right - 200) > 36 or gradient[left] * gradient[right] >= 0:
        return None
    if min(abs(gradient[left]), abs(gradient[right])) < 0.025:
        return None
    return (right - left) * np.median(r - l) * w / (200 * 239.5)


def support_depth(sides):
    """Estimate the setback of a prism behind projecting faces from side silhouettes."""
    values = []
    for p in sides:
        _width, depth, height = p.frame.size
        z = np.linspace(height * 0.07, height * 0.94, 200)
        v = np.linspace(-depth * 0.2, depth * 1.2, 360)
        a = p.sample(0, v[None, :], z[:, None], mask=True) > 127
        if a.any(1).mean() < 0.8:
            continue
        low, _high = scan_extent(a[a.any(1)])
        values.append(np.quantile(v[low], 0.80))
    return np.median(values) if values else 0.0


def ledges(sides, center, width, thick, setback):
    """Fit two planes through the horizontal edge responses in the side images."""
    heights = []
    depths = []
    for p in sides:
        v = np.linspace(0, p.frame.size[1], 300)
        z = np.linspace(center - 1.35 * thick, center + 1.35 * thick, 241)
        image = p.sample(np.sign(p.eye[0]) * width / 2, v[None, :], z[:, None])
        log = np.log1p(image.astype("f"))
        grad = np.abs(cv.Sobel(cv.GaussianBlur(log, (5, 5), 1), cv.CV_32F, 0, 1))
        # The outer edge and an interior colour edge can be visible together.
        response = grad[:, (v > setback * 0.17) & (v < setback * 0.86)].mean(1)
        coord = (z - center) / thick
        weight = response / (response.max() + 1.0e-6)
        i, j = np.meshgrid(
            np.where((coord > -0.99) & (coord < -0.04))[0], np.where((coord > 0.04) & (coord < 0.99))[0]
        )
        score = (
            weight[i]
            + weight[j]
            - 0.48 * (coord[i] + coord[j]) ** 2
            - 4 * (coord[j] - coord[i] - 1) ** 2
        )
        bot, top = i.flat[score.argmax()], j.flat[score.argmax()]
        if min(response[bot], response[top]) < 0.2 or min(weight[bot], weight[top]) < 0.1:
            continue
        heights.append([z[bot], z[top]])
        # Track the two edges beyond the outer silhouette to find the joint.
        strength = sum(grad[k - 10 : k + 11].max(axis=0) for k in (bot, top))
        strength = cv.GaussianBlur(strength[None], (17, 1), 4)[0]
        threshold = 0.32 * np.median(strength[(v > 0.3 * setback) & (v < setback)])
        valid = np.flatnonzero((v > setback) & (strength < threshold))
        if len(valid):
            depths.append(v[valid[0]])
    if not heights:
        return None
    return *np.median(heights, axis=0), np.median(depths) if depths else setback


def top_corner(p, low, high):
    """Intersect the top edge with the known height plane after cancelling vertical offset."""
    _, _depth, h = p.frame.size
    # Projecting the same vertical edge at the top on two different depth
    # planes changes its image row. Measure that shift relative to the centre.
    near = low if p.eye[1] < 0 else high
    if abs(h - p.eye[2]) < 0.14 * h:
        return None
    cam = p.camera
    uv = cam.project(p.frame.world(0, near, h))
    x, y, w, ht = cv.boundingRect(p.mask)
    # Pick the first vertical silhouette on each side of the top face.
    strip = p.mask[y : y + int(ht * 0.12), x : x + w] > 0
    if len(strip) < 10:
        return None
    l, r = scan_extent(strip)
    span = np.median((r - l)[-len(l) // 3 :])
    ids = np.flatnonzero((r - l) > 0.93 * span)
    if span <= 0 or not len(ids):
        return None
    delta = ids[0]
    v = np.linspace(low, high, 150)
    q = cam.project(p.frame.world(0, v, h))
    return v[np.argmin(abs(q[:, 1] - uv[1] - delta))]


def measure_parts(frame, photos, rims):
    width, depth, height = frame.size
    sides = [
        p
        for p in photos
        if abs(p.eye[0]) > 2 * abs(p.eye[1] - depth / 2) and abs(p.eye[0]) > abs(p.eye[2] - height / 2)
    ]
    setback = support_depth(sides)
    if not 0.09 * depth < setback < 0.8 * depth:
        return
    spans = []
    for rim in rims:
        p = photos[rim.image]
        coords = frame.local(rim.lift(p.camera, frame.origin[rim.axis]))
        u, _, z = coords.mean(0)
        w, _, h = np.ptp(coords, axis=0)
        outer = face_width(p, 0, np.linspace(z - 0.24 * h, z + 0.24 * h, 12))
        lip = (outer - w) / 2
        if not 0.01 * w < lip < 0.6 * h or outer > width * 1.15:
            continue
        found = ledges(sides, z, outer, h + 2 * lip, setback)
        if found is None:
            continue
        lo, hi, end = found
        if lo <= 0 or hi >= height or hi - lo < h * 0.95:
            continue
        spans.append((rim, lo, hi, end, outer, w, h, u))
    if len(spans) < 2:
        return
    spans.sort(key=lambda r: r[1])
    data = np.array([s[1:] for s in spans])
    if np.any(data[:-1, 1] >= data[1:, 0]) or np.ptp(data[:, 6]) > 0.1 * width:
        return
    if np.std(data[:, 3]) > 0.12 * width:
        return
    # Repetition alone is not enough: require a common section size.
    for d in (data[:, 1] - data[:, 0], data[:, 4], data[:, 5]):
        if np.ptp(d) > 0.3 * np.median(d):
            return
    if abs(np.median(data[:, 6])) > 0.18 * width:
        return
    # Estimate the supporting cross-section in rows clear of all ledges.
    clear = np.linspace(0.12 * height, 0.94 * height, 150)
    for _, lo, hi, *_ in spans:
        clear = clear[(clear < lo - 0.8 * (hi - lo)) | (clear > hi + 0.8 * (hi - lo))]
    if len(clear) < 10:
        return
    faces = [
        p
        for p in photos
        if abs(p.eye[1] - depth / 2) > 2 * abs(p.eye[0])
        and abs(p.eye[1] - depth / 2) > abs(p.eye[2] - height / 2)
    ]
    if not faces:
        return
    corners = [top_corner(p, setback, depth) for p in faces]
    corners = [
        t
        for t in corners
        if t is not None and setback + 0.08 * (depth - setback) < t < depth - 0.08 * (depth - setback)
    ]
    peak = np.median(corners) if corners else (depth + setback) * 0.5
    girth = np.median([face_width(p, peak, clear) for p in faces])
    if girth < 0.08 * width or girth > width * 1.1:
        return
    ends = []
    for sign, v in [(-1, setback), (1, depth)]:
        vals = [profile(p, clear, v) for p in faces if np.sign(p.eye[1] - depth / 2) == sign]
        vals = [a for a in vals if a is not None and a < girth]
        ends.append(float(np.median(vals)) if vals else girth)
    return (setback, peak, girth, ends, spans)


def base_profile(sides, frame, setback):
    """Detect a thin base projecting beyond both sides of the support."""
    width, depth, height = frame.size
    z = np.linspace(-0.06 * height, 0.10 * height, 161)
    v = np.linspace(-0.1 * depth, 1.1 * depth, 301)
    contact = (v > setback + 0.06 * depth) & (v < 0.93 * depth)
    samples = []
    for p in sides:
        u = np.sign(p.eye[0]) * width / 2
        mask = p.sample(u, v[None, :], z[:, None], mask=True) > 127
        row = int(np.median(mask[:, contact].argmax(0)))
        if row < 4 or row >= len(z) * 0.6:
            continue
        edges = scan_extent(mask[row + 4 : row + 12])[0]
        front = np.median(v[edges])
        image = p.sample(u, v[None, :], z[:, None])
        dy = np.abs(cv.Sobel(np.log1p(image.astype("f")), cv.CV_32F, 0, 1))
        strength = np.median(dy[:, contact], axis=1)
        # Look for the second side of the strip above its contact edge.
        picks = np.flatnonzero((strength[1:-1] >= strength[:-2]) & (strength[1:-1] > strength[2:])) + 1
        peaks = picks[(picks > row + 5) & (picks < row + 38)]
        if len(peaks):
            best = peaks[strength[peaks].argmax()]
            samples.append([front, z[best] - z[row]])
    if not samples:
        return None
    return np.median(samples, axis=0)


def ground_offset(p, depth):
    _width, _, height = p.frame.size
    z = np.linspace(-0.10 * height, 0.10 * height, 200)
    strip = p.face(depth, z, mask=True)[:, 200:280] > 127
    contact = np.median(z[strip.argmax(0)])
    return contact if abs(contact) < 0.06 * height else 0.0


def rounded_return(width, length):
    """A straight extrusion terminating in a round return."""
    r = width / 2
    theta = np.linspace(0, np.pi, 33)
    return np.vstack(
        [[r, 0], np.column_stack([r * np.cos(theta), length - r + r * np.sin(theta)]), [-r, 0]]
    )


def solid_model(frame, photos, rims, parts, hollow, *, mixed=False):
    from manifold3d import CrossSection as Section
    from manifold3d import FillRule, JoinType, Manifold

    from .sections import fillet_solid, repeated_radius

    width, depth, height = frame.size
    setback, peak, girth, (front, back), spans = parts
    sides = [
        p
        for p in photos
        if abs(p.eye[0]) > 2 * abs(p.eye[1] - depth / 2) and abs(p.eye[0]) > abs(p.eye[2] - height / 2)
    ]
    plate = (
        base_profile(sides, frame, setback)
        if width > 1.1 * max(girth, np.median([t[4] for t in spans]))
        else None
    )
    shape = np.array([[front / 2, setback], [girth / 2, peak], [back / 2, depth]])
    xy = np.vstack([shape, shape[::-1] * [-1, 1]])
    profile = Section([xy], FillRule.EvenOdd)
    obj = profile.extrude(height)
    if plate is not None:
        start, thickness = plate
        start = np.clip(start, 0, setback)
        obj += Manifold.cube((width, depth - start, thickness)).translate((-width / 2, start, 0))
    measures = np.array([s[1:] for s in spans])
    # Pool noisy repeated edge lengths, never assume a particular count or pitch.
    length, outer, inner, gap = np.median(measures[:, 2:6], axis=0)
    thick = np.median(measures[:, 1] - measures[:, 0])
    wall = min((outer - inner) * 0.5, (thick - gap) * 0.5)
    if wall < 0.03 * thick or length <= max(outer / 2, setback) or length > depth or 2 * wall >= height:
        return
    radius = repeated_radius(photos, spans, thick) if mixed else 0.0
    if radius:
        radius = min(radius, wall * 1.35)
        # The side image loses the return where it meets the body.
        # Complete the hidden circular segment using its chord at that depth.
        half = np.interp(length, shape[:, 1], shape[:, 0])
        r = outer / 2
        if half < 0.85 * r:
            length = min(depth, length + r - np.sqrt(r * r - half * half))
    void = Manifold()
    if hollow:
        inside = profile.offset(-wall, JoinType.Miter)
        if inside.is_empty():
            return
        void = inside.extrude(height - 2 * wall).translate((0, 0, wall))
    holes = []
    for rim, lo, hi, end, w, w0, h0, u in spans:
        mid = (hi + lo) / 2
        outline = Section([rounded_return(outer, length)])
        solid = outline.extrude(thick).translate((0, 0, -thick / 2))
        if radius:
            solid ^= fillet_solid(outer, thick, length, radius)
        obj += solid.translate((0, 0, mid))
        holes.append((rim, frame.world(0, 0, mid), [inner, gap]))
        if hollow:
            void += outline.offset(-wall, JoinType.Miter).extrude(gap).translate((0, 0, mid - gap / 2))
        reach = 2 * wall if hollow else min(gap, length / 2)
        void += Manifold.cube((inner, reach + wall, gap)).translate((-inner / 2, -wall, mid - gap / 2))
    main = spans[0][0]
    rear = [r for r in rims if r.axis == main.axis and r.sign == -main.sign and r.rectangular]
    if rear:
        # Select a single, best-supported frame per face to prevent double cuts.
        source = max(
            {r.image for r in rear}, key=lambda i: sum(r.quality for r in rear if r.image == i)
        )
        rear = [r for r in rear if r.image == source]
        p = photos[source]
        shift = ground_offset(p, depth)
        rear_coords = [frame.local(r.lift(p.camera, frame.world(0, depth, 0)[r.axis])) for r in rear]
        for rim, coord in zip(rear, rear_coords):
            size, _, gap = np.ptp(coord, axis=0)
            u, _, mid = coord.mean(0)
            mid -= shift
            if abs(u) < 0.25 * back:
                u = 0.0
            if abs(u) + 0.5 * size >= back * 0.49 or mid - gap / 2 <= 0 or mid + gap / 2 >= height:
                continue
            reach = min(0.45 * (depth - peak), max(2 * wall, gap))
            void += Manifold.cube((size, reach + wall, gap)).translate(
                (u - size / 2, depth - reach, mid - gap / 2)
            )
            holes.append((rim, frame.world(u, depth, mid), [size, gap]))
    for rim in sorted(rims, key=lambda r: -r.quality):
        if rim.axis != 2 or rim.sign != -1 or rim.quality < 0.98:
            continue
        if any(r.axis == 2 and r.image != rim.image for r, _, _ in holes):
            continue
        pts = frame.local(rim.lift(photos[rim.image].camera, frame.origin[2]))[:, :2]
        pts[:, 0] -= 0.5 * (pts[:, 0].min() + pts[:, 0].max())
        opening = Section([pts], FillRule.EvenOdd)
        if opening.area() <= 0 or (profile ^ opening).area() < 0.85 * opening.area():
            continue
        opening = opening ^ profile.offset(-0.4 * wall, JoinType.Miter)
        if opening.is_empty():
            continue
        void += opening.extrude((3 if hollow else 1.85) * wall).translate((0, 0, -wall))
        holes.append((rim, frame.world(*pts.mean(0), 0), np.ptp(pts, axis=0)))
    mesh = convert(obj - void, frame)
    return (
        mesh,
        holes,
        {
            "shape": "prism",
            "radius_mm": round(float(radius), 4),
            "body_xy_mm": xy.round(3).tolist(),
            "rim_mm": round(float(wall), 3),
            "base_mm": plate.round(3).tolist() if plate is not None else None,
            "projection_length_mm": round(float(length), 3),
        },
    )


def convert(solid, frame):
    import trimesh

    from .mesh import printable

    if solid.is_empty():
        raise ValueError("有効な面がありません。")
    raw = solid.to_mesh()
    vertices = np.asarray(raw.vert_properties)[:, :3] @ frame.basis + frame.origin
    return printable(trimesh.Trimesh(vertices, raw.tri_verts))


def steps(photos):
    """Estimate a two-level extrusion from interior and silhouette edges.

    Rectify each side onto the supporting plane. A long internal horizontal
    edge must coincide with a decrease in width higher in the silhouette.
    """
    from manifold3d import Manifold

    for p in photos:
        frame = p.frame
        w, d, h = frame.size
        if p.eye[1] >= 0 or abs(p.eye[0]) > abs(p.eye[1]) * 0.35:
            continue
        u = np.linspace(-w * 0.55, w * 0.55, 301)
        z = np.linspace(0, h, 301)
        fg = p.sample(u[None, :], 0, z[:, None], mask=True) > 127
        gray = p.sample(u[None, :], 0, z[:, None]).astype("f")
        if fg.any(1).mean() < 0.85:
            continue
        # Require photometric support away from the silhouette.
        change = np.abs(np.diff(cv.GaussianBlur(gray, (3, 3), 1), n=1, axis=0))
        change *= cv.erode(fg.astype("uint8"), np.ones((11, 11), np.uint8))[1:]
        strength = (change > 1.5).mean(1)
        row = int(np.argmax(strength[20:240])) + 20
        if strength[row] < 0.2 or not 20 < row < 240:
            continue
        # Use a local centre of mass to reduce sampling phase sensitivity.
        ids = np.arange(row - 5, row + 6)
        mid = np.average(z[ids], weights=strength[ids])
        low, high = scan_extent(fg[max(row + 10, 235) : 280])
        if np.std(high - low) > 12:
            continue
        l, r = u[int(np.median(low))], u[int(np.median(high))]
        if not 0.15 * w < r - l < 0.9 * w or l < -w / 2 or r > w / 2:
            continue
        bottom = Manifold.cube((w, d, mid)).translate((-w / 2, 0, 0))
        upper = Manifold.cube((r - l, d, h - mid)).translate((l, 0, mid))
        yield (
            convert(bottom + upper, frame),
            [],
            {"shape": "step", "level_mm": float(mid), "edge_view": p.index + 1},
        )
