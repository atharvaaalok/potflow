"""Opens one of the gallery's results in ParaView: the body coloured by Cp (the gallery's
blue-grey-red scale) and streamlines from a rake upstream, coloured the same way.

In the ParaView app (from this folder):

    POTFLOW_CASE=aircraft /Applications/ParaView-5.13.3.app/Contents/MacOS/paraview \\
        --script=paraview_case.py

Without the app's window, to a picture:

    POTFLOW_CASE=aircraft POTFLOW_SCREENSHOT=aircraft.png \\
        /Applications/ParaView-5.13.3.app/Contents/bin/pvbatch paraview_case.py

Run run.py first. Any file it writes also opens on its own: File > Open, then colour by cp.
"""
import os

from paraview.simple import (Clip, ColorBy, GetActiveCamera, GetActiveViewOrCreate,
                             GetColorTransferFunction, GetScalarBar, Hide, Render, ResetCamera,
                             SaveScreenshot, Show, StreamTracer, Tube, XMLImageDataReader,
                             XMLPolyDataReader)

CASE = os.environ.get("POTFLOW_CASE", "aircraft")
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # the app's --script runs without __file__
    HERE = os.getcwd()
OUT = os.path.join(HERE, "output", CASE)

# Rake of streamline seeds upstream, (start, end, seeds), and how much suction the colours show.
RAKES = {
    "sphere": (((-2.9, 0.0, -2.0), (-2.9, 0.0, 2.0), 30), 1.25),
    "aircraft": (((-1.5, -8.0, -0.15), (-1.5, 8.0, -0.15), 60), 1.5),
    "quadcopter": (((-0.38, -0.27, -0.062), (-0.38, 0.27, -0.062), 40), 2.5),
    "ahmed": (((-0.44, -0.35, 0.2), (-0.44, 0.35, 0.2), 30), 3.0),
    "buildings": (((-225.0, -160.0, 10.0), (-225.0, 190.0, 10.0), 60), 3.0),
    "box": (((-1.9, -1.0, 0.5), (-1.9, 1.0, 0.5), 30), 3.0),
    "table": (((-1.5, -0.8, 0.5), (-1.5, 0.8, 0.5), 30), 1.5),
}
(start, end, seeds), suction = RAKES[CASE]
# Bodies on the ground are solved with their mirror image below it: show only what is above.
ON_GROUND = CASE in ("ahmed", "buildings", "box", "table")

# The gallery's scale: blue arm from -suction to 0, grey at 0, red arm from 0 to 1.
BLUE = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]
RED = ["#fbd3d1", "#f6a8a5", "#f07b7b", "#ec4647", "#c93131", "#a12425", "#761a1b"]


def _rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]


points = []
for k, c in enumerate(BLUE):
    points += [-suction + k * suction / len(BLUE)] + _rgb(c)
points += [0.0] + _rgb("#efefef")
for k, c in enumerate(RED):
    points += [(k + 1) / len(RED)] + _rgb(c)
view = GetActiveViewOrCreate("RenderView")
view.Background = [1, 1, 1]
try:
    view.UseColorPaletteForBackground = 0
except AttributeError:
    pass
view.OrientationAxesVisibility = 1

surface = XMLPolyDataReader(FileName=[os.path.join(OUT, "surface.vtp")])
if ON_GROUND:
    Hide(surface, view)
    surface = Clip(registrationName="above ground", Input=surface, ClipType="Plane")
    surface.ClipType.Origin = [0.0, 0.0, 0.0]
    surface.ClipType.Normal = [0.0, 0.0, 1.0]
    surface.Invert = 0  # keep the side the normal points to
body = Show(surface, view)
ColorBy(body, ("CELLS", "cp"))
body.SetScalarBarVisibility(view, True)

flow = XMLImageDataReader(FileName=[os.path.join(OUT, "flow.vti")])
Hide(flow, view)
lines = StreamTracer(registrationName="streamlines", Input=flow, SeedType="Line")
lines.Vectors = ["POINTS", "velocity"]
lines.SeedType.Point1 = list(start)
lines.SeedType.Point2 = list(end)
lines.SeedType.Resolution = seeds
lines.MaximumStreamlineLength = 1e6
tubes = Tube(registrationName="tubes", Input=lines)
tubes.Radius = 0.002 * sum((b - a) ** 2 for a, b in zip(start, end)) ** 0.5
shown = Show(tubes, view)
ColorBy(shown, ("POINTS", "cp"))

# After ColorBy, which fits the colours to the data's range.
cp_colours = GetColorTransferFunction("cp")
cp_colours.AutomaticRescaleRangeMode = "Never"
cp_colours.RGBPoints = points
cp_colours.NanColor = _rgb("#c9c9c9")
bar = GetScalarBar(cp_colours, view)
bar.Title = "Cp"
bar.ComponentTitle = ""
bar.TitleColor = bar.LabelColor = _rgb("#191919")
bar.RangeLabelFormat = "%-#.3g"

ResetCamera(view)
view.CameraPosition = [-1.0, -1.3, 0.9]
view.CameraFocalPoint = [0.0, 0.0, 0.0]
view.CameraViewUp = [0.0, 0.0, 1.0]
ResetCamera(view)
GetActiveCamera().Dolly(1.5)
Render(view)

if os.environ.get("POTFLOW_SCREENSHOT"):
    SaveScreenshot(os.environ["POTFLOW_SCREENSHOT"], view, ImageResolution=[1600, 1000])
