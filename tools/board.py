import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np

D = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
locations = [(-85, 62), (0, 62), (85, 62), (85, 0), (85, -62), (0, -62), (-85, -62), (-85, 0)]


def corners(i):
    return np.array(locations[i]) + np.array([[-12, 12], [12, 12], [12, -12], [-12, -12]], dtype=float)


def pdf(path):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.units import mm

    c = Canvas(str(path), pagesize=(297 * mm, 210 * mm))
    c.setTitle("Fourview3D | A4 camera pose board")
    c.translate(148.5 * mm, 105 * mm)
    c.scale(mm, mm)
    c.setFont("Helvetica-Bold", 5)
    c.drawString(-134, 90, "FOURVIEW3D   /   CAMERA BOARD")
    c.setFont("Helvetica", 3.3)
    c.drawRightString(134, 90, "A4    /    PRINT AT 100%    /    24 mm    /    4x4-50")
    for i, (x, y) in enumerate(locations):
        a = cv.aruco.generateImageMarker(D, i, 60)[5::10, 5::10]
        for j, k in zip(*np.where(a == 0)):
            c.rect(x - 12 + 4 * k, y + 8 - 4 * j, 4.005, 4.005, fill=1, stroke=0)
    c.setFillColorRGB(0.29, 0.43, 0.48)
    c.setStrokeColorRGB(0.59, 0.68, 0.7)
    c.setLineWidth(0.2)
    for sign in [-1, 1]:
        c.line(sign, 0, sign * 6, 0)
        c.line(0, sign, 0, sign * 6)
    c.setFont("Helvetica-Bold", 3.5)
    c.drawCentredString(0, -80, "01   FRONT")
    c.drawCentredString(118, -1.5, "02   SIDE")
    c.drawCentredString(0, 90, "03   REAR")
    c.drawCentredString(-118, -1.5, "04   SIDE")
    c.line(0, -28, 0, -38)
    c.line(0, -38, 2, -35)
    c.line(0, -38, -2, -35)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.35)
    c.line(-50, -89, 50, -89)
    for x in range(-50, 51, 10):
        c.line(x, -89, x, -85 if x % 50 == 0 else -87)
    c.drawCentredString(0, -96, "100 mm")
    c.save()


def detect(img, f=None):
    h, w = img.shape[:2]
    cc, ids, _ = cv.aruco.ArucoDetector(D).detectMarkers(img)
    points = []
    pix = []
    used = []
    for p, i in zip(cc, [] if ids is None else ids.ravel()):
        if i >= len(locations):
            continue
        points.extend(corners(i))
        pix.extend(p[0])
        used.append(int(i))
    if len(set(used)) < 4:
        raise ValueError("Need four or more visible markers")
    X = np.array(points)
    y = np.array(pix, dtype=float)
    H, ok = cv.findHomography(X, y, cv.RANSAC, 3)
    if H is None or ok.sum() < 14:
        raise ValueError("Too few matches")
    good = ok.ravel().astype(bool)
    X = X[good]
    y = y[good]
    if np.ptp(X[:, 0]) < 110 or np.ptp(X[:, 1]) < 80:
        raise ValueError("Spread markers across the frame")
    if f is None:
        H[:2] -= np.outer([w / 2, h / 2], H[2])
        a, b = H[:, :2].T
        v = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        q = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
        f = np.sqrt(max(0, -v @ q / max(1e-24, v @ v)))
        if not 0.35 * max(w, h) < f < 4 * max(w, h):
            raise ValueError("Unstable focal length. Supply focal length in pixels")
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    obj = np.column_stack([X, np.zeros(len(X))])
    success, r, t = cv.solvePnP(obj, y, K, None)
    if not success:
        raise ValueError("Pose solve failed")
    R = cv.Rodrigues(r)[0]
    toward = -R[2]
    err = np.linalg.norm(cv.projectPoints(obj, r, t, K, None)[0][:, 0] - y, axis=1)
    yaw, pitch, roll = np.degrees(
        [np.arctan2(toward[0], -toward[1]), np.arcsin(toward[2]), np.arctan2(R[0, 2], -R[1, 2])]
    )
    if pitch < 10 or pitch > 78 or np.mean(err) > 3:
        raise ValueError("Unreliable pose; try a 25-55 degree elevation")
    return dict(
        markers=used,
        angles_deg=[yaw, pitch, roll],
        extra_hint=[round(yaw, 1), round(pitch, 1)],
        focal_px=f,
        mean_error_px=np.mean(err),
    )


def main():
    parser = argparse.ArgumentParser(description="Fourview3D marker board, 24 mm ArUco markers")
    cmd = parser.add_subparsers(dest="cmd", required=True)
    cmd.add_parser("pdf").add_argument("path", type=Path)
    detect_cmd = cmd.add_parser("detect")
    detect_cmd.add_argument("image", type=Path)
    detect_cmd.add_argument("--focal-px", type=float)
    args = parser.parse_args()
    if args.cmd == "pdf":
        if args.path.exists():
            parser.error("Output already exists")
        args.path.parent.mkdir(exist_ok=True, parents=True)
        pdf(args.path)
        return
    img = cv.imread(str(args.image))
    if img is None:
        parser.error("Could not read image")
    try:
        result = detect(img, args.focal_px)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
