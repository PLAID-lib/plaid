"""Day/night controls and VTK annotation contrast, without a render window."""

import vtk

from plaid.viewer.trame_app import server as srv


def test_scene_theme_roundtrip_preserves_colormap_and_camera():
    pipeline = srv._VtkPipeline.__new__(srv._VtkPipeline)
    pipeline.renderer = vtk.vtkRenderer()
    pipeline.scalar_bar = vtk.vtkScalarBarActor()
    pipeline.axes_actor = vtk.vtkAxesActor()
    pipeline.lut = vtk.vtkLookupTable()
    pipeline.lut.Build()
    colors = pipeline.lut.GetTableValue(0)
    camera = pipeline.renderer.GetActiveCamera()
    camera.SetPosition(3, 4, 5)
    for dark in (False, True, False):
        pipeline.set_theme(dark)
        expected_bg = (0.12, 0.12, 0.14) if dark else (0.96, 0.96, 0.97)
        expected_fg = (0.94, 0.94, 0.95) if dark else (0.12, 0.12, 0.14)
        assert pipeline.renderer.GetBackground() == expected_bg
        assert pipeline.scalar_bar.GetTitleTextProperty().GetColor() == expected_fg
        assert pipeline.scalar_bar.GetLabelTextProperty().GetColor() == expected_fg
        for axis in ("X", "Y", "Z"):
            caption = getattr(pipeline.axes_actor, f"Get{axis}AxisCaptionActor2D")()
            assert caption.GetCaptionTextProperty().GetColor() == expected_fg
        assert camera.GetPosition() == (3, 4, 5)
        assert pipeline.lut.GetTableValue(0) == colors
