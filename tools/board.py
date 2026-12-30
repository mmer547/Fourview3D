import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from fourview.markers import DICTIONARY as D
from fourview.markers import LOCATIONS as locations
from fourview.markers import (
    calibrate,
    correspondence,
    detect_corners,
)
from fourview.markers import corners as corners


def pdf(path):
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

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
    shape = img.shape[:2]
    tags = detect_corners(cv.cvtColor(img, cv.COLOR_BGR2GRAY) if img.ndim == 3 else img)
    if len(tags) < 4:
        raise ValueError("Need four or more visible markers")
    cam = calibrate([tags], [shape], focal=None if f is None else f / max(shape))[0]
    X, y = correspondence(cam.tags)
    if len(cam.tags) < 4 or np.ptp(X[:, 0]) < 110 or np.ptp(X[:, 1]) < 80:
        raise ValueError("Spread markers across the frame")
    R = cam.R
    toward = -R[2]
    err = np.linalg.norm(cam.project(np.c_[X, np.zeros(len(X))]) - y, axis=1)
    yaw, pitch, roll = np.degrees(
        [np.arctan2(toward[0], -toward[1]), np.arcsin(toward[2]), np.arctan2(R[0, 2], -R[1, 2])]
    )
    if pitch < 10 or pitch > 78 or np.mean(err) > 3:
        raise ValueError("Unreliable pose; try a 25-55 degree elevation")
    return dict(
        markers=sorted(cam.tags),
        angles_deg=[yaw, pitch, roll],
        extra_hint=[round(yaw, 1), round(pitch, 1)],
        focal_px=cam.f,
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
