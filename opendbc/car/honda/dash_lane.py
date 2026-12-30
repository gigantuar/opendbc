"""
CAN FD Hondas with openpilot longitudinal control: the lane the dash draws.

The dash draws the lane from the radar's LANE_PATH, which holds 40 lateral offsets of the lane's center from the car's
center line, at 40 distances ahead. The valid points come first, a 2047 ends the lane, and RADAR_LEAD repeats the number
of valid points. With the radar silenced openpilot sends both, fitted to the driving model's two lane lines.
"""
import numpy as np

POINTS = 40
DISTANCES = np.linspace(2.0, 100.0, POINTS)  # m ahead, of each point
# offset units per meter to the side, by distance ahead. This is the radar's own scale, fitted against its lanes
GAIN = 29.3 + 0.243 * DISTANCES - 0.00228 * DISTANCES ** 2

NO_POINT = 2047
OFFSET_MAX = 2046

# The radar's lane is 6 points when there is none to draw and grows with speed to 23
IDLE_POINTS = 6
MAX_POINTS = 23
POINTS_AT_STANDSTILL = 6.74
POINTS_PER_MS = 0.862

# A line is drawn from this model probability on, and stays drawn down to the lower one
LINE_ON_PROB = 0.25
LINE_OFF_PROB = 0.10
HALF_LANE = 1.65  # m, from a lane line to the center when only that line is trusted

# A drawn point moves by no more than this per update, which is the full scale in 2 s at the 50 Hz of LANE_PATH
SLEW_STEP = OFFSET_MAX / (2.0 * 50.0)


class DashLane:
  def __init__(self):
    self.offsets = self._ended_after(IDLE_POINTS, [0] * IDLE_POINTS)
    self.length = IDLE_POINTS
    self.left_line = False
    self.right_line = False
    self._left_trusted = False
    self._right_trusted = False
    self._drawn: np.ndarray | None = None

  @staticmethod
  def _ended_after(n: int, offsets) -> list[int]:
    return [int(v) for v in offsets[:n]] + [NO_POINT] * (POINTS - n)

  def _center(self, model):
    """The lane's center as (x, y) from the model's two nearest lane lines, y to the right. None if neither is trusted"""
    left = right = False
    if model is not None and len(model.laneLines) >= 3 and len(model.laneLineProbs) >= 3 and len(model.laneLines[1].x) > 0:
      probs = model.laneLineProbs
      left = probs[1] >= (LINE_OFF_PROB if self._left_trusted else LINE_ON_PROB)
      right = probs[2] >= (LINE_OFF_PROB if self._right_trusted else LINE_ON_PROB)
    # a line that is lost has to reach the higher probability again, also when both are lost together
    self._left_trusted, self._right_trusted = left, right
    if not (left or right):
      return None

    lines = model.laneLines
    y_left, y_right = np.array(lines[1].y), np.array(lines[2].y)
    if left and right:
      y = (y_left + y_right) / 2.0
    elif right:
      y = y_right - HALF_LANE
    else:
      y = y_left + HALF_LANE
    return np.array(lines[1].x, dtype=float), y

  def update(self, model, v_ego: float) -> None:
    """`model` is openpilot's modelV2, or None while there is none"""
    center = self._center(model)
    # a lane with a value that is not a number is not drawn
    if center is not None and not all(np.isfinite(c).all() for c in center):
      center = None
    if center is None or center[0].size < 2 or center[0].max() < DISTANCES[-1]:
      # no lane is drawn, so no line is reported either
      self.left_line = self.right_line = False
      self._drawn = None
      self.offsets = self._ended_after(IDLE_POINTS, [0] * IDLE_POINTS)
      self.length = IDLE_POINTS
      return

    self.left_line, self.right_line = self._left_trusted, self._right_trusted
    # the radar's offsets are to the left
    target = np.clip(np.round(-GAIN * np.interp(DISTANCES, *center)), -OFFSET_MAX, OFFSET_MAX)
    if self._drawn is None:
      self._drawn = target
    else:
      self._drawn = self._drawn + np.clip(target - self._drawn, -SLEW_STEP, SLEW_STEP)

    self.length = max(IDLE_POINTS, min(MAX_POINTS, round(POINTS_AT_STANDSTILL + POINTS_PER_MS * v_ego)))
    self.offsets = self._ended_after(self.length, np.round(self._drawn))
