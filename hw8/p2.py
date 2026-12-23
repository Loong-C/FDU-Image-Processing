
import vtk


reader = vtk.vtkNIFTIImageReader()
reader.SetFileName("img/image_lr.nii")
reader.Update()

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


mapper = vtk.vtkPolyDataMapper()
mapper.SetInputConnection(contour.GetOutputPort())
mapper.ScalarVisibilityOff()


actor = vtk.vtkActor()
actor.SetMapper(mapper)

prop = actor.GetProperty()
prop.SetColor(0.85, 0.65, 0.55)
prop.SetAmbient(0.2)
prop.SetDiffuse(0.7)
prop.SetSpecular(0.3)
prop.SetSpecularPower(30)
prop.SetInterpolationToPhong()

renderer = vtk.vtkRenderer()
renderer.AddActor(actor)
renderer.SetBackground(0.12, 0.15, 0.20)

light = vtk.vtkLight()
light.SetLightTypeToHeadlight()
light.SetIntensity(1.0)
renderer.AddLight(light)

renderer.ResetCamera()
camera = renderer.GetActiveCamera()
camera.Azimuth(30)
camera.Elevation(20)
renderer.ResetCameraClippingRange()

window = vtk.vtkRenderWindow()
window.AddRenderer(renderer)
window.SetSize(1000, 800)
window.SetWindowName("HW8.2")

interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)
interactor.SetInteractorStyle(
    vtk.vtkInteractorStyleTrackballCamera()
)


interactor.Initialize()
window.Render()

capture = vtk.vtkWindowToImageFilter()
capture.SetInput(window)
capture.Update()

writer = vtk.vtkPNGWriter()
writer.SetFileName("img/hw8_2_result.png")
writer.SetInputConnection(capture.GetOutputPort())
writer.Write()

interactor.Start()
