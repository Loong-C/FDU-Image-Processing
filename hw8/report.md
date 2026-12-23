# 图像处理 HW8 报告

## HW8-1 基于 VTK 的等值面渲染

实验使用 Python 环境调用 VTK（版本 9.7.3）完成三维体数据的等值面提取与渲染。


### 渲染流程

1. **数据读取**：使用 `vtkNIFTIImageReader` 读取 `img/image_lr.nii`。
2. **等值面提取**：使用 `vtkMarchingCubes`（Marching Cubes 算法）提取等值面，等值面阈值设为 `200`，并调用 `ComputeNormalsOn()` 计算表面法向量。
3. **映射与材质光照**：通过 `vtkPolyDataMapper`（关闭标量着色）与 `vtkActor` 构建渲染对象。表面颜色设为 `(0.85, 0.65, 0.55)`，采用 Phong 着色模型（`SetInterpolationToPhong()`），环境光、漫反射、镜面反射系数分别为 `0.2`、`0.7`、`0.3`，高光指数为 `30`。
4. **场景与交互**：场景背景色设为 `(0.12, 0.15, 0.20)`，添加强度为 `1.0` 的头灯（`vtkLight.SetLightTypeToHeadlight()`）；相机方位角与俯仰角分别设为 `30°` 和 `20°`；渲染窗口大小为 `1000 × 800`，交互方式采用 `vtkInteractorStyleTrackballCamera`。

核心代码为：

```python
reader = vtk.vtkNIFTIImageReader()
reader.SetFileName("img/image_lr.nii")
reader.Update()

contour = vtk.vtkMarchingCubes()
contour.SetInputConnection(reader.GetOutputPort())
contour.SetValue(0, 200)
contour.ComputeNormalsOn()
contour.Update()

prop = actor.GetProperty()
prop.SetColor(0.85, 0.65, 0.55)
prop.SetAmbient(0.2)
prop.SetDiffuse(0.7)
prop.SetSpecular(0.3)
prop.SetSpecularPower(30)
prop.SetInterpolationToPhong()
```

### 实验结果

![图1：心脏 CT 数据等值面渲染结果（阈值 200）](img/hw8_1_result.png)

由图1可见，渲染结果清晰呈现了心脏腔室、大血管及右侧肋骨等结构，光照与明暗层次正常；但表面较为粗糙，周围存在较多由噪声导致的碎片化面单元。

源代码：[p1.py](p1.py)。

## HW8-2 等值面碎片消除

### 方法说明

采用**预处理滤波**的方法消除碎片化面单元：在 `vtkMarchingCubes` 提取等值面之前，使用 `vtkImageGaussianSmooth` 对三维体数据施加三维高斯平滑，参数设为 `Dimensionality=3`、标准差 `(0.7, 0.7, 0.7)`、半径因子 `(3.0, 3.0, 3.0)`，以抑制图像中的高频噪声和局部灰度抖动。随后沿用 HW8-1 的阈值 `200`、光照材质与相机参数进行提取和渲染。

核心代码为：

```python
gaussian = vtk.vtkImageGaussianSmooth()
gaussian.SetInputConnection(reader.GetOutputPort())
gaussian.SetDimensionality(3)
gaussian.SetStandardDeviations(0.7, 0.7, 0.7)
gaussian.SetRadiusFactors(3.0, 3.0, 3.0)
gaussian.Update()

contour = vtk.vtkMarchingCubes()
contour.SetInputConnection(gaussian.GetOutputPort())
contour.SetValue(0, 200)
contour.ComputeNormalsOn()
contour.Update()
```

### 实验结果

![图2：三维高斯平滑后的等值面渲染结果](img/hw8_2_result.png)

| 指标 | HW8-1（原始） | HW8-2（高斯平滑） |
| --- | ---: | ---: |
| 顶点数 | 124,957 | 55,168 |
| 面单元数 | 238,924 | 107,872 |
| 连通区域数 | 2,874 | 202 |

由图2和统计结果可见，三维高斯平滑显著减少了噪声引起的碎片化面单元（连通区域数由 2,874 降至 202，面单元数由 238,924 降至 107,872），等值面表面更加光滑，同时保留了心脏与大血管等主体结构。若需进一步去除较大的非目标孤立块（如周围残余骨骼或零星片段），可结合 `vtkPolyDataConnectivityFilter` 筛选最大连通区域或按区域规模过滤。

源代码：[p2.py](p2.py)。
