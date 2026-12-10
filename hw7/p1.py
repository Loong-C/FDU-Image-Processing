import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def rotate(x, y, cx, cy, angle):
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)

    rx = c * (x - cx) - s * (y - cy) + cx
    ry = s * (x - cx) + c * (y - cy) + cy

    return rx, ry


def locally_affine(x, y, h, w):
    cx1, cy1 = w / 4, h / 2
    cx2, cy2 = w * 3 / 4, h / 2
    r = min(h, w) / 8
    d1 = np.maximum(np.hypot(x - cx1, y - cy1) - r, 0)
    d2 = np.maximum(np.hypot(x - cx2, y - cy2) - r, 0)
    w1 = d2**2 / (d1**2 + d2**2)
    w2 = d1**2 / (d1**2 + d2**2)
    x1, y1 = rotate(x, y, cx1, cy1, -30)
    x2, y2 = rotate(x, y, cx2, cy2, 30)
    return w1 * x1 + w2 * x2, w1 * y1 + w2 * y2


def inverse_warp(image):
    h, w = image.shape
    y, x = np.indices((h, w))
    sx, sy = locally_affine(x, y, h, w)
    valid = (sx >= 0) & (sx <= w - 1) & \
            (sy >= 0) & (sy <= h - 1)
    sx = np.clip(sx, 0, w - 1)
    sy = np.clip(sy, 0, h - 1)
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    a = sx - x0
    b = sy - y0
    result = (
        (1 - a) * (1 - b) * image[y0, x0]
        + a * (1 - b) * image[y0, x1]
        + (1 - a) * b * image[y1, x0]
        + a * b * image[y1, x1]
    )
    result[~valid] = 0
    return result.astype(np.uint8)


image = np.array(Image.open("img/image.png").convert("L"))
result = inverse_warp(image)

Image.fromarray(result).save("img/result.png")

plt.subplot(121)
plt.imshow(image, cmap="gray", vmin=0, vmax=255)
plt.title("Original")
plt.axis("off")

plt.subplot(122)
plt.imshow(result, cmap="gray", vmin=0, vmax=255)
plt.title("Locally Affine")
plt.axis("off")

plt.tight_layout()
plt.show()