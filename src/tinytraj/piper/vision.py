import numpy as np
import cv2


def cup_tokens(rgb):
    r, g, b = cv2.split(rgb.astype(np.int16))
    mask = ((r > b - 4) & (g > 55) & (r > 65) & (g > r * 0.46)).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    found = []
    for c in cs:
        area = cv2.contourArea(c)
        if not 2100 < area < 8000:
            continue
        center, axes, ang = cv2.fitEllipse(c)
        if not (43 < min(axes) and max(axes) < 112):
            continue
        found.append((center, axes, area))
    return sorted(found, key=lambda p: p[0][1])


def bottle_pixels(rgb):
    r, g, b = cv2.split(rgb.astype("i2"))
    white = (
        (r > 117) & (g > 115) & (b > 98) & (np.abs(r - g) < 36) & (np.abs(g - b) < 42)
    )
    white[:90] = False
    white[:, :225] = False
    cnts = cv2.findContours(
        white.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    pts = np.concatenate([c[:, 0] for c in cnts if cv2.contourArea(c) > 90], axis=0)
    ang = np.deg2rad(np.arange(8, 84, 1))
    U = np.stack([np.cos(ang), np.sin(ang)], 1)
    proj = pts @ U.T
    d = proj.max(0) - proj
    best = (d < 1.8).sum(0).argmax()
    u = U[best]
    v = np.array([-u[1], u[0]])
    face = pts[d[:, best] < 3.5]
    base = (
        u * np.percentile(proj[:, best], 99.5)
        + v * ((face @ v).max() + (face @ v).min()) * 0.5
    )
    scores = []
    # Count red, green and blue print inside a narrow strip along the bottle.
    yy, xx = np.ogrid[: len(rgb), : rgb.shape[1]]
    dx = base[0] - xx
    dy = base[1] - yy
    s = dx * u[0] + dy * u[1]
    roi = (s > 22) & (s < 136) & (abs(dx * v[0] + dy * v[1]) < 24)
    for mask in [
        (r - g > 38) & (r - b > 40),
        (g - r > 45) & (g - b > 21),
        (b - g > 37) & (b - r > 65),
    ]:
        scores.append(int((roi & mask).sum()))
    return base, u, np.array(scores), len(face)


def wrist_features(im, bottle):
    # pixel center at one horizontal cross-section, plus bottle label likelihood
    im = cv2.resize(im, (192, 192), interpolation=cv2.INTER_AREA)
    r, g, b = cv2.split(im.astype("i2"))
    if bottle:
        target = (r > 130) & (g > 140) & (b > 140)
        sl = slice(64, 95)
    else:
        target = (r > 130) & (g > 112) & (r > b - 5)
        sl = slice(171, 188)
    yy, xx = np.nonzero(target[sl])
    if len(xx) < 50:
        center = np.nan
    else:
        center = float((np.percentile(xx, 4) + np.percentile(xx, 96)) / 2.0)
    band = np.s_[82:153, 44:160]
    col = np.array(
        [
            ((r - g > 50) & (r - b > 55))[band].sum(),
            ((g - r > 46) & (g - b > 25))[band].sum(),
            ((b - g > 55) & (b - r > 110))[band].sum(),
        ]
    )
    return center, col
