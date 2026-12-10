# 图像处理 HW7 报告

## 局部仿射变换

以 `img/image.png` 中的建筑照片为实验对象，将其转换为灰度图像。在大小为 $h\times w$ 的图像中设置两个圆形控制区域，圆心分别为 $C_1=(w/4,h/2)$ 和 $C_2=(3w/4,h/2)$，半径均为 $r=\min(h,w)/8$。两个区域分别绕各自圆心旋转 $-30^\circ$ 和 $30^\circ$，构成局部刚性变换：

$$G_i(X)=R(\theta_i)(X-C_i)+C_i,$$

$$R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}.$$

点 $X$ 到控制区域的距离为 $d_i(X)=\max(\|X-C_i\|_2-r,0)$。采用指数为 2 的反距离加权，将两个局部变换融合为整体空间变换：

$$D(X)=w_1(X)G_1(X)+w_2(X)G_2(X),$$

$$w_1=\frac{d_2^2}{d_1^2+d_2^2},\qquad w_2=\frac{d_1^2}{d_1^2+d_2^2}.$$

当 $X$ 位于某个控制区域内时，对应权重为 1，其余区域则由两个变换加权得到。核心代码为：

```python
d1 = max(math.sqrt((x - cx1)**2 + (y - cy1)**2) - r, 0)
d2 = max(math.sqrt((x - cx2)**2 + (y - cy2)**2) - r, 0)

w1 = d2**2 / (d1**2 + d2**2)
w2 = d1**2 / (d1**2 + d2**2)

x1, y1 = rotate(x, y, cx1, cy1, -30)
x2, y2 = rotate(x, y, cx2, cy2, 30)

sx = w1 * x1 + w2 * x2
sy = w1 * y1 + w2 * y2
```

## 反向图像变换

直接令反向坐标映射 $T^{-1}=D$，遍历输出图像的所有像素，从原图像的对应位置取值：

$$g(x,y)=f(D(x,y))=f(s_x,s_y).$$

对于非整数来源坐标，令 $x_0=\lfloor s_x\rfloor$、$y_0=\lfloor s_y\rfloor$，$a=s_x-x_0$、$b=s_y-y_0$，采用双线性插值计算灰度值：

$$\begin{aligned}
g(x,y)={}&(1-a)(1-b)f(x_0,y_0)+a(1-b)f(x_1,y_0)\\
&+(1-a)bf(x_0,y_1)+abf(x_1,y_1).
\end{aligned}$$

其中 $x_1=\min(x_0+1,w-1)$，$y_1=\min(y_0+1,h-1)$。来源坐标越界时返回 0，输出图像尺寸保持不变。核心代码为：

```python
for y in range(h):
    for x in range(w):
        sx, sy = locally_affine(x, y, h, w)
        result[y, x] = bilinear(image, sx, sy)
```

## 实验结果

![图1：原图与局部仿射变换结果](img/Figure_1.png)

由图1可见，图像左右两侧发生方向相反的旋转，中间区域连续过渡，使原本平直的建筑边缘和台阶产生明显弯曲。由于采用反向映射，图像中的局部旋转方向与坐标映射的方向相反。图像上方及边缘的黑色区域来自越界补零。

源代码：[p1.py](p1.py)。
