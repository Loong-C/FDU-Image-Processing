import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def rotate(x, y, cx, cy, angle):
    theta = angle * math.pi / 180
    c = math.cos(theta)
    s = math.sin(theta)

    rx = c * (x - cx) - s * (y - cy) + cx
    ry = s * (x - cx) + c * (y - cy) + cy

    return rx, ry


def locally_affine(x, y, h, w):
    cx1, cy1 = w / 4, h / 2
    cx2, cy2 = 3 * w / 4, h / 2
    r = min(h, w) / 8

    d1 = math.sqrt((x - cx1)**2 + (y - cy1)**2) - r
    d2 = math.sqrt((x - cx2)**2 + (y - cy2)**2) - r

    d1 = max(d1, 0)
    d2 = max(d2, 0)

    w1 = d2**2 / (d1**2 + d2**2)
    w2 = d1**2 / (d1**2 + d2**2)

    x1, y1 = rotate(x, y, cx1, cy1, -30)
    x2, y2 = rotate(x, y, cx2, cy2, 30)

    sx = w1 * x1 + w2 * x2
    sy = w1 * y1 + w2 * y2

    return sx, sy


def bilinear(image, sx, sy):
    h, w = image.shape
    if sx < 0 or sx > w - 1 or sy < 0 or sy > h - 1:
        return 0
    x0 = int(sx)
    y0 = int(sy)
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    a = sx - x0
    b = sy - y0
    value = (
        (1 - a) * (1 - b) * image[y0, x0]
        + a * (1 - b) * image[y0, x1]
        + (1 - a) * b * image[y1, x0]
        + a * b * image[y1, x1]
    )

    return round(value)


def inverse_warp(image):
    h, w = image.shape
    result = np.zeros((h, w), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            sx, sy = locally_affine(x, y, h, w)
            result[y, x] = bilinear(image, sx, sy)

    return result


image = np.array(Image.open("img/image.png").convert("L"))
result = inverse_warp(image)

Image.fromarray(result).save("img/result.png")

plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result, cmap="gray")
plt.title("Locally Affine")
plt.axis("off")

plt.tight_layout()
plt.show()