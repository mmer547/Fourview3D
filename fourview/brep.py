"""Shared-edge AP214 advanced B-rep writer, using mm like the STL."""

import io

import numpy as np

from .step import header


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-12 or not np.isfinite(length):
        raise ValueError("Unsupported direction")
    return v / length


class Writer:
    def __init__(self, xyz):
        self.stream = io.BytesIO()
        self.stream.write(header(advanced=True).encode("ascii"))
        self.xyz = xyz
        self.num = 22
        self.vertices = {}
        self.edges = {}
        self.usage = {}
        self.faces = []
        self.named = {}

    def add(self, r):
        self.num += 1
        k = f"#{self.num}"
        self.stream.write(f"{k}={r};\n".encode("ascii"))
        return k

    def vector(self, x):
        return "(%.15E,%.15E,%.15E)" % tuple(x)

    def pt(self, p):
        return self.add(f"CARTESIAN_POINT('',{self.vector(p)})")

    def direction(self, p):
        return self.add(f"DIRECTION('',{self.vector(p)})")

    def frame(self, p, n, u=None):
        if u is None:
            u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        return self.add(
            f"AXIS2_PLACEMENT_3D('',{self.pt(p)},{self.direction(n)},{self.direction(u)})"
        )

    def plane(self, p, n):
        return self.add(f"PLANE('',{self.frame(p, n)})")

    def circle(self, p, n, r, u):
        return self.add(f"CIRCLE('',{self.frame(p, n, u)},{r:.15E})")

    def cylinder(self, c, u):
        return self.add(
            f"CYLINDRICAL_SURFACE('',{self.frame(c.center, c.axis, u)},{c.radius:.15E})"
        )

    def spline(self, p, knots=None):
        # Clamped degree two on free-form patches, cubic on trimmed intersections.
        controls = ",".join(self.pt(v) for v in p)
        if knots is None:
            knots = [0.0] * len(p) + [1.0] * len(p)
        k, m = np.unique(knots, return_counts=True)
        mult = ",".join(map(str, m))
        values = ",".join("%.15E" % v for v in k)
        return self.add(
            f"B_SPLINE_CURVE_WITH_KNOTS('',{m[0] - 1},({controls}),.UNSPECIFIED.,.F.,.F.,({mult}),({values}),.UNSPECIFIED.)"
        )

    def surface(self, p):
        # Concatenate degree-two spans without moving their control nets.
        count = (len(p) - 1) // 2
        mult = "3," + "2," * (count - 1) + "3"
        knots = ",".join(f"{i}." for i in range(count + 1))
        controls = ",".join("(" + ",".join(self.pt(x) for x in row) + ")" for row in p)
        return self.add(
            f"B_SPLINE_SURFACE_WITH_KNOTS('',2,2,({controls}),.UNSPECIFIED.,.F.,.F.,.F.,({mult}),(3,3),({knots}),(0.,1.),.UNSPECIFIED.)"
        )

    def vertex(self, i):
        if i not in self.vertices:
            self.vertices[i] = self.add(f"VERTEX_POINT('',{self.pt(self.xyz[i])})")
        return self.vertices[i]

    def edge(self, a, b, curve=None):
        key = (min(a, b), max(a, b))
        if key not in self.edges:
            if curve is None:
                d = self.xyz[b] - self.xyz[a]
                vec = self.add(f"VECTOR('',{self.direction(unit(d))},{norm(d):.15E})")
                curve = self.add(f"LINE('',{self.pt(self.xyz[a])},{vec})")
            entity = self.add(f"EDGE_CURVE('',{self.vertex(a)},{self.vertex(b)},{curve},.T.)")
            self.edges[key] = (a, entity)
            self.usage[key] = []
        start, entity = self.edges[key]
        self.usage[key].append(start == a)
        return self.add(f"ORIENTED_EDGE('',*,*,{entity},{'.T.' if start == a else '.F.'})")

    def face(self, loops, surface, positive=True, *, tag=""):
        b = []
        for i, edges in enumerate(loops):
            loop = self.add(f"EDGE_LOOP('',({','.join(edges)}))")
            bound = "FACE_BOUND" if i else "FACE_OUTER_BOUND"
            b.append(self.add(f"{bound}('',{loop},.T.)"))
        self.faces.append(
            self.add(
                f"ADVANCED_FACE('{tag}',({','.join(b)}),{surface},{'.T.' if positive else '.F.'})"
            )
        )

        if tag:
            self.named.setdefault(tag, []).append(int(self.faces[-1][1:]))

    def finish(self):
        # Each edge must occur twice with opposite orientations.
        if any(len(v) != 2 or v[0] == v[1] for v in self.usage.values()):
            raise ValueError("open edges")
        refs = ",\n".join(",".join(self.faces[k : k + 12]) for k in range(0, len(self.faces), 12))
        self.stream.write(
            f"#22=CLOSED_SHELL('',({refs}));\nENDSEC;\nEND-ISO-10303-21;\n".encode("ascii")
        )
        return self.stream.getvalue()
