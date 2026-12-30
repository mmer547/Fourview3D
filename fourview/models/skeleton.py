"""An original parametric, clothed standing figure. Unit height = 1700.
All node centres and radii are affine in the shape variables. No template mesh."""

import numpy as np


def unit_sphere():
    a, b = np.meshgrid(np.arange(24) * 2 * np.pi / 24, np.linspace(-np.pi / 2, np.pi / 2, 13))
    return np.column_stack(
        [(np.cos(a) * np.cos(b)).ravel(), (np.sin(a) * np.cos(b)).ravel(), np.sin(b).ravel()]
    )


SPHERE = unit_sphere()
RING = np.column_stack(
    [np.cos(np.arange(48) * np.pi / 24), np.sin(np.arange(48) * np.pi / 24), np.zeros(48)]
)


class Form:
    def __init__(self):
        self.names = []
        self.ranges = []
        self.factors = []
        one = np.zeros(180)
        one[0] = 1.0
        self.one = one

        def var(name, avg, sd, lo, hi):
            self.names.append(name)
            self.ranges.append(((lo - avg) / sd, (hi - avg) / sd))
            a = avg * one
            a[len(self.names)] = sd
            return a

        def zero(name, sd, limit):
            return var(name, 0, sd, -limit, limit)

        def penalize(v, s):
            self.factors.append(v / s)

        self.nodes = {}
        self.parts = []
        self.joints = {}

        def node(name, x, y, z, rx, ry, rz):
            vals = [x, y, z - 850 * one, rx, ry, rz]
            self.nodes[name] = np.stack([v if isinstance(v, np.ndarray) else one * v for v in vals])
            return name

        def round_node(name, x, y, z, r):
            return node(name, x, y, z, r, r, r)

        # Ring interpolation allows the waist, jacket and hips to change independently.
        pelvis = var("hip_level", 812, 40, 715, 895)
        shoulder = var("shoulder_level", 1375, 40, 1280, 1450)
        head_h = var("head_height", 228, 23, 182, 292)
        head_w = var("head_half_width", 85, 14, 58, 140)
        head_d = var("head_half_depth", 101, 16, 70, 165)
        head_x = zero("head_forward", 36, 110)
        top = 1700 * one
        neck = var("neck_radius", 60, 13, 37, 108)
        torso_z = [pelvis - 20 * one, pelvis + 15 * one]
        torso_z += [pelvis + (shoulder - pelvis) * u for u in (0.16, 0.30, 0.47, 0.63, 0.77, 0.90, 1.0)]
        torso_z += [shoulder + one * 35, shoulder + one * 69, shoulder + one * 89]
        ys = [122, 155, 174, 176, 165, 183, 190, 194, 189, 174, 115, 68]
        xs = [72, 95, 111, 112, 108, 120, 130, 123, 106, 90, 73, 60]
        sections = []
        for j, (z, x, y) in enumerate(zip(torso_z, xs, ys)):
            cx = zero("spine_%02d" % j, 19, 75)
            rx = var("depth_%02d" % j, x, 34, 42, 235)
            ry = var("width_%02d" % j, y, 37, 50, 285)
            name = node("spine" + str(j), cx, 0, z, rx, ry, 0)
            if j:
                self.parts.append(("loft", sections[-1], name))
            sections.append(name)
            if j >= 2:
                for v, sd in zip((0, 3, 4), (9.0, 17.0, 22.0)):
                    a, b, c = [self.nodes[m][v] for m in sections[-3:]]
                    penalize((a - 2 * b + c) - (a - 2 * b + c)[0] * one, sd)
        self.sections = sections
        a = round_node("neck_base", 0, 0, shoulder + 60 * one, neck)
        b = round_node("throat", head_x * 0.65, 0, top - 0.73 * head_h, neck * 0.94)
        self.parts.append(("stroke", a, b))
        node("head", head_x, 0, top - head_h * 0.5, head_d, head_w, head_h * 0.5)
        node(
            "jaw",
            head_x - head_d * 0.18,
            0,
            top - 0.714 * head_h,
            head_d * 0.79,
            head_w * 0.83,
            head_h * 0.296,
        )
        nose = var("face_projection", 15, 10, 2, 38)
        node("nose", head_x - head_d * 0.87, 0, top - head_h * 0.574, nose + 0.13 * head_d, 17, 24)
        for j in ["head", "jaw", "nose"]:
            self.parts.append(("ball", j, j))
        self.joints.update(head="head", neck="throat", pelvis="spine1")
        arm_y = var("shoulder_span", 178, 32, 120, 266)
        elbow_h = var("elbow_height", 1100, 65, 945, 1260)
        wrist_h = var("wrist_height", 852, 75, 676, 1110)
        ankle_y = var("stance", 150, 63, 64, 355)
        elbow_y = var("elbow_span", 307, 58, 162, 486)
        wrist_y = var("wrist_span", 410, 94, 171, 741)
        knee_y = var("knee_span", 117, 43, 56, 287)
        thigh_y = var("hip_span", 88, 22, 50, 158)
        hip_x = zero("hip_x", 18, 76)
        knee_x = zero("knee_x", 24, 94)
        ankle_x = zero("ankle_x", 38, 145)
        elbow_x = zero("elbow_x", 44, 172)
        wrist_x = var("wrist_x", -34, 66, -290, 160)
        knee_h = var("knee_level", 478, 42, 355, 606)
        sr = var("sleeve_upper", 70, 18, 36, 118)
        er = var("sleeve_mid", 52, 12, 28, 105)
        wr = var("sleeve_cuff", 38, 10, 23, 79)
        palm = var("palm_radius", 42, 10, 24, 73)
        fingers = var("fingertip_radius", 29, 8, 16, 53)
        hand_len = var("hand_length", 135, 28, 72, 206)
        hip_r = var("thigh", 94, 19, 55, 150)
        knee_r = var("knee", 66, 16, 36, 128)
        ankle_r = var("cuff", 53, 13, 30, 96)
        calf_delta = zero("calf", 10, 25)
        bicep = zero("bicep", 9, 23)
        forearm = zero("forearm", 8, 21)
        shoe_d = var("shoe_length_half", 130, 18, 85, 195)
        shoe_w = var("shoe_width_half", 61, 12, 36, 104)
        shoe_h = var("shoe_height_half", 55, 13, 30, 98)
        shoe_x = var("shoe_offset", -49, 24, -110, -5)
        # Antisymmetric pose parameters avoid forcing the two sides to coincide.
        shift = zero("arm_difference", 26, 107)
        raisehand = zero("hand_difference", 29, 124)
        step = zero("step_difference", 25, 95)
        bend = zero("elbow_difference", 15, 64)
        sway = zero("knee_difference", 14, 49)
        arm_reach = zero("reach_difference", 36, 146)
        flex = zero("flexion_difference", 17, 83)
        for sign, label in [(-1, "L"), (1, "R")]:

            def chain(data):
                prev = None
                for tag, x, y, z, r in data:
                    name = round_node(label + tag, x, y * sign, z, r)
                    if prev:
                        self.parts.append(("stroke", prev, name))
                    if tag in ["Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle", "Hand"]:
                        self.joints[name] = name
                    prev = name

            wy = wrist_y + shift * sign
            ey = elbow_y + bend * sign
            hz = wrist_h + raisehand * sign
            ex = elbow_x + sign * flex
            wx = wrist_x + sign * arm_reach
            chain(
                [
                    ("Shoulder", 0, arm_y, shoulder - 19 * one, sr),
                    (
                        "Bicep",
                        ex * 0.5,
                        0.5 * (arm_y + ey),
                        0.5 * (shoulder + elbow_h) - 10 * one,
                        0.5 * (sr + er) + bicep,
                    ),
                    ("Elbow", ex, ey, elbow_h + raisehand * 0.38 * sign, er),
                    (
                        "Forearm",
                        ex * 0.55 + wx * 0.45,
                        ey * 0.55 + wy * 0.45,
                        0.55 * elbow_h + 0.45 * hz,
                        er * 0.55 + wr * 0.45 + forearm,
                    ),
                    ("Wrist", wx, wy, hz, wr),
                    ("Hand", wx + (wx - ex) * 0.23, wy + (wy - ey) * 0.26, hz - hand_len * 0.50, palm),
                    ("Tips", wx + (wx - ex) * 0.43, wy + (wy - ey) * 0.5, hz - hand_len, fingers),
                ]
            )
            ky = knee_y + sign * sway
            ax = ankle_x + step * sign
            chain(
                [
                    ("Hip", hip_x, thigh_y, pelvis + 42 * one, hip_r),
                    ("Knee", knee_x + step * 0.38 * sign, ky, knee_h, knee_r),
                    (
                        "Calf",
                        knee_x * 0.56 + ax * 0.44 + step * 0.21 * sign,
                        ky * 0.56 + ankle_y * 0.44,
                        knee_h * 0.56 + 46 * one,
                        knee_r * 0.56 + ankle_r * 0.44 + calf_delta,
                    ),
                    ("Ankle", ax, ankle_y, 97 * one, ankle_r),
                ]
            )
            foot = node(label + "Shoe", ax + shoe_x, sign * ankle_y, shoe_h, shoe_d, shoe_w, shoe_h)
            self.parts.append(("ball", foot, foot))
            ear = node(label + "Ear", head_x, sign * head_w * 0.98, top - 0.55 * head_h, 18, 11, 28)
            self.parts.append(("ball", ear, ear))
        self.n = len(self.names)
        self.reg = np.stack(self.factors)[:, 1 : self.n + 1]
        self.bounds = np.array(self.ranges).T
        self.keys = list(self.nodes)
        self.params = np.stack(list(self.nodes.values()))[:, :, : self.n + 1]
        self.params = self.params.copy()
        self.indices = {k: i for i, k in enumerate(self.keys)}
        self.rings = []
        start = 0
        points = []
        for name, row in zip(self.keys, self.params):
            dirs = RING if name in sections else SPHERE
            data = row[None, :3] + dirs[:, :, None] * row[None, 3:]
            self.rings.append(np.arange(start, start + len(data)))
            points.append(data)
            start += len(data)
        self.poly = []
        for _, a, b in self.parts:
            i, j = self.indices[a], self.indices[b]
            self.poly.append(self.rings[i] if i == j else np.r_[self.rings[i], self.rings[j]])
        P = np.vstack(points)
        self.mean = P[:, :, 0].copy()
        self.deriv = P[:, :, 1:].copy()
        # Only a few variables act on each vertex.
        from scipy.sparse import csr_matrix

        self.fast = csr_matrix(self.deriv.reshape(-1, self.n))

    def points(self, s):
        return self.mean + (self.fast @ s).reshape(-1, 3)

    def nodes_at(self, s):
        return {k: r for k, r in zip(self.keys, self.params @ np.r_[1.0, s])}


def warp(xyz, pose, get_jac=False):
    """Small per-photo trunk lean and independent arm swings. Reference pose is view 0."""
    x, y, z = xyz.T
    a = np.clip(z / 840.0, 0, 1)
    b = np.clip((np.abs(y) - 215) / 222.0, 0, 1) * np.clip((z + 395) / 210.0, 0, 1)
    left = b * (y < 0)
    right = b * (y >= 0)
    result = xyz.copy()
    result[:, 0] += a * pose[0] + left * pose[2] + right * pose[3]
    result[:, 1] += a * pose[1] + left * pose[4] + right * pose[5]
    if not get_jac:
        return result
    J = np.zeros((len(x), 3, 6))
    J[:, 0, 0] = J[:, 1, 1] = a
    J[:, 0, 2] = J[:, 1, 4] = left
    J[:, 0, 3] = J[:, 1, 5] = right
    d = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
    d[:, :2, 2] += np.outer(((z > 0) & (z < 840)) / 840.0, pose[:2])
    for i in [0, 1]:
        t = np.where(y < 0, pose[2 + 2 * i], pose[3 + 2 * i])
        d[:, i, 1] += (
            t * np.sign(y) * ((abs(y) > 215) & (abs(y) < 437)) * np.clip((z + 395) / 210.0, 0, 1) / 222.0
        )
        d[:, i, 2] += t * np.clip((abs(y) - 215) / 222.0, 0, 1) * ((z > -395) & (z < -185)) / 210.0
    return result, d, J
