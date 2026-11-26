import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def add_noise(image, p):
    noisy = image.copy()
    r = np.random.random(image.shape)
    noisy[r < p / 2] = 0
    noisy[r > 1 - p / 2] = 255
    return noisy


def k_means(image, k):
    pixels = image.flatten()
    centers = np.linspace(image.min(), image.max(), k)
    labels = np.zeros(len(pixels), dtype=int)

    while True:
        for i in range(len(pixels)):
            distances = [abs(pixels[i] - c) for c in centers]
            labels[i] = np.argmin(distances)

        new_centers = centers.copy()
        for j in range(k):
            group = pixels[labels == j]
            if len(group) > 0:
                new_centers[j] = group.mean()

        if np.array_equal(centers, new_centers):
            break

        centers = new_centers

    return labels.reshape(image.shape)


def otsu(image):
    best_score = -1
    threshold = 0

    for t in range(256):
        a = image[image <= t]
        b = image[image > t]

        if len(a) == 0 or len(b) == 0:
            continue

        w0 = len(a) / image.size
        w1 = len(b) / image.size
        score = w0 * w1 * (a.mean() - b.mean()) ** 2

        if score > best_score:
            best_score = score
            threshold = t

    return image > threshold


image = np.array(Image.open("img/image.png").convert("L"))
noisy = add_noise(image, 0.001)

result_otsu = otsu(noisy)
result_k2 = k_means(noisy, 2)
result_k3 = k_means(noisy, 3)

images = [image, noisy, result_otsu, result_k2, result_k3]
titles = ["Original", "Noisy", "Otsu", "K-means K=2", "K-means K=3"]

plt.figure(figsize=(15, 4))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.savefig("result.png")
plt.show()