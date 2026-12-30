"""ISO 10303-21 / AP214 faceted or fitted solids, in the original millimetre frame."""

import io
from datetime import datetime, timezone

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import verify


def tolerance_mm(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value < np.inf:
        raise ValueError("STEPの簡略化量は0以上の有限な数値（mm）で指定してください。")
    return float(value)


def simplify(mesh, tolerance):
    """Reduce only the STEP copy. Back off if holes, scale or volume change too much."""
    import manifold3d as md

    solid = md.Manifold(
        md.Mesh64(
            np.ascontiguousarray(mesh.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh.faces, dtype=np.uint64),
        )
    )
    if solid.status() != md.Error.NoError:
        return mesh, 0.0
    for delta in (tolerance, tolerance * 0.5, tolerance * 0.25):
        raw = solid.simplify(delta).to_mesh64()
        if not 0 < len(raw.tri_verts) < len(mesh.faces):
            continue
        other = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
        try:
            verify(other)
        except ValueError:
            continue
        if (
            other.euler_number == mesh.euler_number
            and np.max(abs(other.bounds - mesh.bounds)) <= tolerance
            and abs(other.volume / mesh.volume - 1) <= 0.01
        ):
            return other, delta
    return mesh, 0.0


def boundary(triangles, vertices, normal):
    """Cancel internal edge pairs and order outer and inner wires by winding."""
    edges = set()
    for a, b, c in triangles.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            if (v, u) in edges:
                edges.remove((v, u))
            else:
                edges.add((u, v))
    # Keep separate triangles when boundary loops meet at a vertex.
    chain = dict(sorted(edges))
    if len(chain) != len(edges) or len(set(chain.values())) != len(edges):
        return None
    outer = None
    holes = []
    while chain:
        start = next(iter(chain))
        loop = [start]
        while (v := chain.pop(loop[-1])) != start:
            loop.append(v)
        xyz = vertices[loop] - vertices[start]
        area = np.cross(xyz, np.roll(xyz, -1, axis=0)).sum(axis=0) @ normal
        if len(loop) < 3 or area == 0:
            return None
        if area > 0:
            if outer is not None:
                return None
            outer = loop
        else:
            holes.append(loop)
    return [outer, *holes] if outer is not None else None


def patches(mesh):
    """Join only adjacent coplanar faces. Never delete a vertex on a shared edge."""
    normals = mesh.face_normals
    a, b = mesh.face_adjacency.T
    flat = np.linalg.norm(normals[a] - normals[b], axis=1) < 1e-8
    n = len(mesh.faces)
    graph = coo_matrix((np.ones(flat.sum()), (a[flat], b[flat])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    for i in np.flatnonzero(counts[labels] == 1):
        yield [mesh.faces[i]], normals[i]
    order = np.argsort(labels, kind="stable")
    stop = counts.cumsum()
    for i in np.flatnonzero(counts > 1):
        ids = order[stop[i] - counts[i] : stop[i]]
        faces = mesh.faces[ids]
        normal = normals[ids[0]]
        points = mesh.vertices[np.unique(faces)]
        loops = None
        if np.max(abs((points - points[0]) @ normal)) < 1e-8:
            loops = boundary(faces, mesh.vertices, normal)
        if loops:
            yield loops, normal
        else:
            for j in ids:
                yield [mesh.faces[j]], normals[j]


def header(*, advanced=False):
    description = "Fitted" if advanced else "Faceted"
    representation = "ADVANCED" if advanced else "FACETED"
    solid = "MANIFOLD_SOLID_BREP" if advanced else "FACETED_BREP"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('{description} solid in millimetres'),'2;1');
FILE_NAME('Fourview3D.step','{timestamp}',('Fourview3D'),('Fourview3D'),'Fourview3D','Fourview3D','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('core data for automotive mechanical design processes');
#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);
#3=PRODUCT_CONTEXT('',#1,'mechanical');
#4=PRODUCT('Fourview3D','Fourview3D','',(#3));
#5=PRODUCT_DEFINITION_FORMATION('','',#4);
#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#7=PRODUCT_DEFINITION('design','',#5,#6);
#8=PRODUCT_DEFINITION_SHAPE('','',#7);
#9=SHAPE_DEFINITION_REPRESENTATION(#8,#10);
#10={representation}_BREP_SHAPE_REPRESENTATION('',(#11,#15),#16);
#11=AXIS2_PLACEMENT_3D('',#12,#13,#14);
#12=CARTESIAN_POINT('',(0.,0.,0.));
#13=DIRECTION('',(0.,0.,1.));
#14=DIRECTION('',(1.,0.,0.));
#15={solid}('Fourview3D',#22);
#16=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#20))
 GLOBAL_UNIT_ASSIGNED_CONTEXT((#17,#18,#19)) REPRESENTATION_CONTEXT('','3D'));
#17=(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.));
#18=(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.));
#19=(NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT());
#20=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),#17,'distance_accuracy_value','');
#21=PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#4));
"""


def encode(mesh):
    stream = io.BytesIO()
    stream.write(header().encode("ascii"))
    number = 22

    def entity(record):
        nonlocal number
        number += 1
        stream.write(f"#{number}={record};\n".encode("ascii"))
        return f"#{number}"

    def vector(xyz):
        return "(%.15E,%.15E,%.15E)" % tuple(xyz)

    # POLY_LOOP shares point references across faces. Generate them lazily
    # because some vertices disappear inside a merged planar patch.
    xyz = mesh.vertices
    points = {}
    faces = []
    for loops, normal in patches(mesh):
        bounds = []
        for i, loop in enumerate(loops):
            for v in loop:
                if v not in points:
                    points[v] = entity(f"CARTESIAN_POINT('',{vector(xyz[v])})")
            refs = ",".join(points[v] for v in loop)
            poly = entity(f"POLY_LOOP('',({refs}))")
            tag = "FACE_BOUND" if i else "FACE_OUTER_BOUND"
            bounds.append(entity(f"{tag}('',{poly},.T.)"))
        a, b = loops[0][:2]
        axis = entity(f"DIRECTION('',{vector(normal)})")
        ref = entity(f"DIRECTION('',{vector(xyz[b] - xyz[a])})")
        frame = entity(f"AXIS2_PLACEMENT_3D('',{points[a]},{axis},{ref})")
        plane = entity(f"PLANE('',{frame})")
        faces.append(entity(f"FACE_SURFACE('',({','.join(bounds)}),{plane},.T.)"))
    stream.write(b"#22=CLOSED_SHELL('',(")
    for i in range(0, len(faces), 12):
        if i:
            stream.write(b",\n")
        stream.write(",".join(faces[i : i + 12]).encode("ascii"))
    stream.write(b"));\nENDSEC;\nEND-ISO-10303-21;\n")
    return stream.getvalue(), len(faces)


def check_cad(cad, tolerance):
    if cad is False:
        return
    if not (cad is True or isinstance(cad, str) and cad in ("standard", "fine")) or tolerance:
        raise ValueError("CAD曲面の設定を確認してください。STEPの簡略化量とは併用できません。")
    from .cad import require_cad

    require_cad()


def export_step(stl, tolerance=0.0, *, cad=False, _capture=None):
    """Convert the actual exported STL bytes. Return STEP bytes and audit fields."""
    tolerance = tolerance_mm(tolerance)
    check_cad(cad, tolerance)
    try:
        source = trimesh.load(io.BytesIO(stl), file_type="stl")
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("STLを読み込めません。") from exc
    if (
        not isinstance(source, trimesh.Trimesh)
        or source.is_empty
        or not np.isfinite(source.vertices).all()
    ):
        raise ValueError("有効なSTLファイルを指定してください。")
    # The normals stored in binary STL can refer to the unrounded model.
    # Recompute the supporting planes from the actual shared vertex positions.
    source = trimesh.Trimesh(source.vertices, source.faces, process=False)
    verify(source)
    if cad:
        from .cad import fit_cad

        candidate = fit_cad(source, "fine" if cad == "fine" else "standard", capture=_capture)
        if candidate is not None:
            return candidate
    mesh, used = simplify(source, tolerance) if tolerance else (source, 0.0)
    if not np.all(np.linalg.norm(mesh.face_normals, axis=1) > 0.99):
        raise ValueError("STEPの平面を定義できない微小な三角形があります。")
    data, count = encode(mesh)
    return data, dict(
        **(
            {"method": "fallback", "checked": False, "reason": "surface_fit_rejected"}
            if cad
            else {}
        ),
        format="AP214 FACETED_BREP",
        unit="mm",
        faces=count,
        triangles_before=len(source.faces),
        triangles_after=len(mesh.faces),
        requested_mm=tolerance,
        simplification_mm=used,
        size_mm=mesh.extents.tolist(),
        volume_mm3=float(mesh.volume),
        volume_change_pct=float(100 * (mesh.volume / source.volume - 1)),
        max_bound_shift_mm=float(np.max(abs(mesh.bounds - source.bounds))),
    )
