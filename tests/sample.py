"""Synthetic 'scanned' floor plan for tests and demos."""

import cv2
import numpy as np


def make_plan(skew_deg: float = 1.2, noise: bool = True, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W, H = 1800, 1300
    img = np.full((H, W), 255, np.uint8)
    wall = 14
    # outer walls
    cv2.rectangle(img, (150, 150), (1650, 1150), 0, wall)
    # interior walls with a door gap
    cv2.line(img, (800, 150), (800, 620), 0, wall)
    cv2.line(img, (800, 760), (800, 1150), 0, wall)
    cv2.line(img, (150, 700), (620, 700), 0, wall)
    cv2.line(img, (1200, 150), (1200, 1150), 0, 8)
    # door swing (thin arc + leaf)
    cv2.ellipse(img, (800, 620), (140, 140), 0, 0, 90, 0, 2)
    cv2.line(img, (800, 620), (940, 620), 0, 3)
    # thin dimension line with ticks
    cv2.line(img, (150, 80), (1650, 80), 0, 2)
    for x in (150, 800, 1200, 1650):
        cv2.line(img, (x - 12, 92), (x + 12, 68), 0, 2)
    # 45 deg stair hatch
    for i in range(6):
        cv2.line(img, (1250 + i * 60, 1100), (1250 + i * 60 + 300, 800), 0, 2)
    # medium-weight kitchen counter
    cv2.rectangle(img, (850, 200), (1130, 270), 0, 4)
    # text
    cv2.putText(img, "LIVING", (400, 450), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 0, 3)
    # skew like a scan
    M = cv2.getRotationMatrix2D((W / 2, H / 2), skew_deg, 1.0)
    img = cv2.warpAffine(img, M, (W, H), borderValue=255)
    if noise:
        img = cv2.GaussianBlur(img, (3, 3), 0)
        n = rng.normal(0, 18, img.shape)
        img = np.clip(img + n, 0, 255).astype(np.uint8)
        for _ in range(300):  # dust specks
            x, y = rng.integers(0, W), rng.integers(0, H)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(1, 3)), 0, -1)
    return img


if __name__ == "__main__":
    import sys
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else "sample_plan.png", make_plan())


TEXT_LABELS = ["LIVING ROOM", "KITCHEN", "3600", "BED 2", "SECTION A-A", "1:100", "D01"]


def make_text_sheet(seed: int = 0) -> np.ndarray:
    """Drawing-style lettering: labels, a dimension sitting on its line, small tags, and
    vertical text reading bottom-to-top."""
    F = cv2.FONT_HERSHEY_SIMPLEX
    img = np.full((900, 1400), 255, np.uint8)
    places = [((100, 150), 1.2, 3), ((700, 150), 1.0, 2), ((560, 300), 0.8, 2), ((900, 300), 0.7, 2),
              ((100, 500), 1.0, 2), ((600, 500), 0.6, 1), ((900, 500), 0.6, 2)]
    for text, (p, sc, th) in zip(TEXT_LABELS, places):
        cv2.putText(img, text, p, F, sc, 0, th, cv2.LINE_AA)
    cv2.line(img, (80, 310), (1150, 310), 0, 2)  # dimension line just under "3600"
    tmp = np.full((60, 300), 255, np.uint8)
    cv2.putText(tmp, "2400 TYP", (10, 40), F, 0.9, 0, 2, cv2.LINE_AA)
    img[550:850, 1250:1310] = cv2.rotate(tmp, cv2.ROTATE_90_COUNTERCLOCKWISE)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = np.random.default_rng(seed).normal(0, 10, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_curve_sheet(skew_deg: float = 0.8, seed: int = 1) -> np.ndarray:
    """Curves an architectural scan contains: a round column, door swings, a thick curved
    wall, a rounded-corner counter, an oval table and a freeform (S-shaped) path."""
    W, H = 1600, 1100
    img = np.full((H, W), 255, np.uint8)
    cv2.circle(img, (200, 200), 60, 0, 3)                                   # column r=60
    cv2.line(img, (450, 120), (450, 360), 0, 12)                            # wall
    cv2.line(img, (450, 360), (650, 360), 0, 3)                             # door leaf
    cv2.ellipse(img, (450, 360), (200, 200), 0, -90, 0, 0, 2)               # swing r=200, 90°
    cv2.ellipse(img, (1050, 700), (380, 380), 0, 200, 320, 0, 12)           # curved wall r=380, 120°
    x0, y0, x1, y1, r = 150, 700, 600, 950, 50                              # rounded counter
    for a, b in [((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                 ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))]:
        cv2.line(img, a, b, 0, 3)
    for (cx, cy), st in [((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)]:
        cv2.ellipse(img, (cx, cy), (r, r), 0, st, st + 90, 0, 3)
    cv2.ellipse(img, (1300, 220), (170, 90), 0, 0, 360, 0, 3)               # oval table
    xs = np.linspace(800, 1450, 300)                                        # freeform S path
    ys = 950 + 70 * np.sin((xs - 800) / 650 * 2 * np.pi)
    cv2.polylines(img, [np.stack([xs, ys], 1).round().astype(np.int32)], False, 0, 3, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), skew_deg, 1.0)
    img = cv2.warpAffine(img, M, (W, H), borderValue=255)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    noise = np.random.default_rng(seed).normal(0, 12, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)
