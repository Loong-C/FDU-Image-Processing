# 图像处理 HW6 报告

## HW6-1 K-means 图像分割

以 `img/image.png` 中的脑部灰度图像为实验对象，加入总概率 $p=0.001$ 的椒盐噪声，即分别以 $p/2$ 的概率将像素置为 0 和 255，其余保持不变。分别进行 Otsu 二值化和 $K=2,3$ 的 K-means 分割。

K-means 的目标是最小化类内平方误差：

$$J=\sum_{i=0}^{N-1}(I_i-\mu_{L_i})^2.$$

在灰度范围内均匀初始化聚类中心，交替更新类别标签与各类均值，直至中心不再变化：

$$L_i=\arg\min_j|I_i-\mu_j|,\qquad \mu_j=\frac{\sum_{i:L_i=j}I_i}{\sum_{i:L_i=j}1}.$$

核心迭代代码为：

```python
for i in range(len(pixels)):
    distances = [abs(pixels[i] - c) for c in centers]
    labels[i] = np.argmin(distances)
new_centers = centers.copy()
for j in range(k):
    group = pixels[labels == j]
    if len(group) > 0:
        new_centers[j] = group.mean()
```

Otsu 遍历灰度阈值，选择使类间方差最大的阈值 $T$：

$$T^*=\arg\max_T\omega_0\omega_1(\mu_0-\mu_1)^2.$$

![图1：原图、污染图像、Otsu 及 K-means 二类与三类分割结果（复现）](img/figure_1.png)

本次复现实验中，Otsu 阈值为 58，主要分离脑部与背景；二类 K-means 的中心约为 23.60 和 144.59，分类边界约为 84.09，保留了更多内部灰度差异。两者约有 21.21% 的像素分类不同。虽然二者的全局优化目标等价，但 K-means 的迭代求解可能收敛至局部最优。三类分割进一步区分了背景、中灰度与高灰度区域。

椒盐噪声使部分像素的灰度变为极值，导致误分类，也可能影响中心估计。由于算法未利用空间邻域信息，分割结果中会出现孤立噪点。可在分割前使用中值滤波以减少误分类。

源代码：[p1,py](p1.py)。

## HW6-2 形态学操作

将 `zmic_fdu_noise.bmp` 中的黑色文字记为前景 1，白色背景记为 0，采用 $5\times5$ 的方形结构元 $B=\{-2,-1,0,1,2\}^2$。膨胀与腐蚀分别取邻域最大值和最小值：

$$(I\oplus B)(x,y)=\max_{(i,j)\in B} I(x+i,y+j),$$

$$(I\ominus B)(x,y)=\min_{(i,j)\in B} I(x+i,y+j).$$

对图像进行零填充后逐像素提取窗口，分别用 `window.max()` 和 `window.min()` 实现膨胀与腐蚀。先进行开操作去除离散点，再进行闭操作填补小孔洞：

$$I_{\mathrm{out}}=(I\circ B)\bullet B,
\quad I\circ B=(I\ominus B)\oplus B,
\quad I\bullet B=(I\oplus B)\ominus B.$$

核心处理代码为：

```python
def opening(image, size=5):
    return dilate(erode(image, size), size)

def closing(image, size=5):
    return erode(dilate(image, size), size)

binary = (image == 0).astype(np.uint8)
opened = opening(binary)
result = closing(opened)
result = (1 - result) * 255
```

![图2：原始噪声图像、形态学处理结果与目标图像](img/comparison.png)

由图2可见，开操作与闭操作去除了文字外部的离散点、细线及内部的异常孔洞。

源代码：[p2.py](p2.py)。
