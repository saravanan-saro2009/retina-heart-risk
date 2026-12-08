import cv2, numpy as np

def looks_like_fundus(img):
    s = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
    k = 40
    corners = np.concatenate([gray[:k,:k].ravel(), gray[:k,-k:].ravel(),
                              gray[-k:,:k].ravel(), gray[-k:,-k:].ravel()])
    corners_dark = corners.mean() < 50
    mask = gray > 25
    if mask.sum() < 100:
        return False
    area_ok = 0.25 < mask.mean() < 0.97
    r, g, b = [float(s[..., i][mask].mean()) for i in range(3)]
    warm = r > 1.15 * g and r > 1.5 * b
    return bool(corners_dark and area_ok and warm)
