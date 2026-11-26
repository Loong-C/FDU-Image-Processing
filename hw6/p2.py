import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def dilate(image, size=5):
    h, w = image.shape
    r = size // 2
    padded = np.pad(image, r, constant_values=0)
    result = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+size, j:j+size]
            result[i, j] = window.max()

    return result


def erode(image, size=5):
    h, w = image.shape
    r = size // 2
    padded = np.pad(image, r, constant_values=0)
    result = np.zeros_like(image)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+size, j:j+size]
            result[i, j] = window.min()

    return result


def opening(image, size=5):
    return dilate(erode(image, size), size)


def closing(image, size=5):
    return erode(dilate(image, size), size)


image = np.array(Image.open("img/zmic_fdu_noise.bmp").convert("L"))
target = np.array(Image.open("img/zmic_fdu.bmp").convert("L"))


binary = (image == 0).astype(np.uint8)

opened = opening(binary)
result = closing(opened)


opened = (1 - opened) * 255
result = (1 - result) * 255

images = [image, result, target]
titles = ["Original", "Opening + Closing", "Target"]

plt.figure(figsize=(12, 10))

for i in range(3):
    plt.subplot(3, 1, i + 1)
    plt.imshow(images[i], cmap="gray", vmin=0, vmax=255)
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("img/comparison.png")
Image.fromarray(result).save("img/result.png")
plt.show()