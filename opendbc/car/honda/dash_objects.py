"""
CAN FD Hondas with openpilot longitudinal control: the cars the dash draws.

The dash draws cars from the radar's HUD_OBJECTS, which has 10 slots, one per frame, with slot 0 for the lead car. Each
car has an OBJECT_ID that stays the same for as long as it is the same car. With the radar silenced openpilot sends the
driving model's lead car in slot 0 and, where the model sees them as other cars, its two further lead predictions in
slots 1 and 2.
"""
import math
from dataclasses import dataclass

MAX_OBJECT_ID = 31  # 1-31, 0 for an empty slot
CAR = 7             # CAR_TYPE
LONG_DIST_MAX = 194.0  # m, below the value of an empty slot
LAT_DIST_MAX = 204.7   # m

# The model's lead is drawn from this probability on, stays drawn down to the lower one, and is carried on at its
# relative speed for a moment when it drops out
LEAD_ON_PROB = 0.5
LEAD_OFF_PROB = 0.35
LEAD_HOLD_TIME = 0.6  # s

# A further lead prediction is another car when it is this far from every car already drawn, in distance or to the side
OTHER_CAR_MIN_DISTANCE = 5.0  # m
OTHER_CAR_MIN_LATERAL = 1.5   # m
OTHER_CAR_SLOTS = (1, 2)

ROTATION_STEP = 1.5  # m of lateral offset per step of ROTATION
ROTATION_MAX = 6


def lateral_scale(distance: float) -> float:
  """What a lateral offset in meters is multiplied by for the dash to draw the car on the lane it draws"""
  d = min(max(float(distance), 2.0), 100.0)
  # 0.35 puts a car on a lane drawn at 6.27 + 0.0106 d + 0.000354 d^2 units per meter. The lane is drawn at the radar's scale
  return 0.35 * ((29.3 + 0.243 * d - 0.00228 * d ** 2) / (6.27 + 0.0106 * d + 0.000354 * d ** 2))


def rotation(lateral_left: float) -> int:
  # a car to the left is drawn turned to the left, which is negative
  steps = min(round(abs(lateral_left) / ROTATION_STEP), ROTATION_MAX)
  return -steps if lateral_left > 0 else steps


@dataclass
class Lead:
  status: bool = False
  d_rel: float = 0.0
  y_rel: float = 0.0  # m, to the left
  v_rel: float = 0.0
  prob: float = 0.0


def leads_from_model(model, v_ego: float) -> list[Lead]:
  """The model's three lead predictions: now, and 2 s and 4 s ahead. Most of the time all three are the same car"""
  leads = []
  for i in range(3):
    lead = Lead()
    if model is not None and len(model.leadsV3) > i and len(model.leadsV3[i].x) > 0:
      m = model.leadsV3[i]
      # the model's lateral is to the right
      found = Lead(bool(m.prob >= LEAD_ON_PROB), float(m.x[0]), -float(m.y[0]), float(m.v[0]) - v_ego, float(m.prob))
      # a prediction with a value that is not a number is not taken as a car
      if all(math.isfinite(v) for v in (found.d_rel, found.y_rel, found.v_rel, found.prob)):
        lead = found
    leads.append(lead)
  return leads


class CarIdentity:
  """
  The OBJECT_ID of one drawn car. The model doesn't say when its lead becomes another car, so a new ID is given when a
  lead appears and when its distance jumps. To find a jump, the distance is predicted from the relative speed, and a new
  ID is due when the measured distance is far from the prediction.
  """
  JUMP = 8.0          # m between measured and predicted distance
  PREDICTION_TAU = 1.5  # s, the prediction closes in on the measurement at this time constant
  MIN_TIME = 1.5      # s from one new ID to the next

  def __init__(self):
    self.object_id = 0
    self.tracking = False
    self.predicted = 0.0
    self.last_time = 0.0
    self.new_id_time = -1e9

  def update(self, present: bool, d_rel: float, v_rel: float, now: float) -> int:
    if not present:
      self.object_id = 0
      self.tracking = False
      return 0

    new_car = not self.tracking
    if self.tracking:
      dt = max(now - self.last_time, 1e-3)
      self.predicted += v_rel * dt
      self.predicted += min(dt / self.PREDICTION_TAU, 1.0) * (d_rel - self.predicted)
      new_car = abs(d_rel - self.predicted) > self.JUMP and now - self.new_id_time > self.MIN_TIME
    self.last_time = now

    if new_car:
      self.object_id = self.object_id % MAX_OBJECT_ID + 1
      self.new_id_time = now
      self.predicted = d_rel
    self.tracking = True
    return self.object_id


class Smoother:
  """
  Steadies a drawn car's position. The distance follows the relative speed, so real movement isn't delayed, and closes in
  on the measurement, a limited step at a time, so one bad measurement barely moves it. The lateral position is low-pass
  filtered. A new OBJECT_ID means another car, so the position jumps to it.
  """
  DISTANCE_TAU = 0.6  # s
  LATERAL_TAU = 0.5   # s
  MIN_SPEED = 0.5     # m/s, the relative speed is used from here up
  MAX_ERROR = 1.5     # m, the largest difference from the measurement that is acted on in one step

  def __init__(self):
    self.object_id = 0
    self.d = 0.0
    self.y = 0.0
    self.time = 0.0

  def update(self, d_rel: float, y_rel: float, v_rel: float, object_id: int, now: float) -> tuple[float, float]:
    if object_id != self.object_id:
      self.object_id, self.d, self.y, self.time = object_id, d_rel, y_rel, now
      return d_rel, y_rel

    dt = max(now - self.time, 1e-3)
    self.time = now
    if abs(v_rel) >= self.MIN_SPEED:
      self.d += v_rel * dt
    error = min(max(d_rel - self.d, -self.MAX_ERROR), self.MAX_ERROR)
    self.d += (1.0 - math.exp(-dt / self.DISTANCE_TAU)) * error
    self.y += (1.0 - math.exp(-dt / self.LATERAL_TAU)) * (y_rel - self.y)
    return self.d, self.y


class DashObjects:
  def __init__(self):
    self.lead_identity = CarIdentity()
    self.lead_smoother = Smoother()
    self.lead_drawn = False
    self.last_lead: Lead | None = None
    self.last_lead_time = -1e9

    self.other_identity = {slot: CarIdentity() for slot in OTHER_CAR_SLOTS}
    self.other_smoother = {slot: Smoother() for slot in OTHER_CAR_SLOTS}
    self.other_id = dict.fromkeys(OTHER_CAR_SLOTS, 0)

  def _drawn_lead(self, lead: Lead, now: float) -> Lead:
    if lead.prob >= (LEAD_OFF_PROB if self.lead_drawn else LEAD_ON_PROB):
      self.lead_drawn = True
      self.last_lead = lead
      self.last_lead_time = now
      return Lead(True, lead.d_rel, lead.y_rel, lead.v_rel, lead.prob)
    if self.lead_drawn and self.last_lead is not None and now - self.last_lead_time < LEAD_HOLD_TIME:
      last = self.last_lead
      return Lead(True, last.d_rel + last.v_rel * (now - self.last_lead_time), last.y_rel, last.v_rel, last.prob)
    self.lead_drawn = False
    self.last_lead = None
    return Lead()

  @staticmethod
  def _object(object_id: int, is_lead: bool, d: float, y: float, scale: float) -> dict:
    return {
      'OBJECT_ID': object_id,
      'IS_LEAD_CAR': int(is_lead),
      'CAR_TYPE': CAR,
      'ROTATION': rotation(y / scale),
      'LONG_DIST': min(max(d, 0.0), LONG_DIST_MAX),
      'LAT_DIST': min(max(y, -LAT_DIST_MAX), LAT_DIST_MAX),
    }

  def update(self, leads: list[Lead], slot: int, now: float) -> dict | None:
    """
    Called once per HUD_OBJECTS frame with the model's leads and the slot the frame is for. Every car's state moves on
    in every call. Returns the signal values of the car in that slot, or None for an empty slot.
    """
    lead = self._drawn_lead(leads[0], now)
    lead_id = self.lead_identity.update(lead.status, lead.d_rel, lead.v_rel, now)
    scale = lateral_scale(lead.d_rel)
    d, y = self.lead_smoother.update(lead.d_rel, scale * lead.y_rel, lead.v_rel, lead_id, now)
    objects = {0: self._object(lead_id, True, d, y, scale)} if lead.status else {}

    ids_in_use = {lead_id} if lead.status else set()
    drawn = [(lead.d_rel, lead.y_rel)] if lead.status else []
    for other_slot, other in zip(OTHER_CAR_SLOTS, leads[1:], strict=False):
      another_car = other.status and all(abs(other.d_rel - d_rel) >= OTHER_CAR_MIN_DISTANCE or abs(other.y_rel - y_rel) >= OTHER_CAR_MIN_LATERAL
                                         for d_rel, y_rel in drawn)
      new_id = self.other_identity[other_slot].update(another_car, other.d_rel, other.v_rel, now)
      if not another_car:
        self.other_id[other_slot] = 0
        continue

      # a car keeps the ID it was first drawn with, unless another car now has it
      object_id = self.other_id[other_slot]
      if object_id == 0 or object_id in ids_in_use:
        object_id = new_id
        while object_id in ids_in_use:
          object_id = object_id % MAX_OBJECT_ID + 1
        self.other_id[other_slot] = object_id
      ids_in_use.add(object_id)

      scale = lateral_scale(other.d_rel)
      d, y = self.other_smoother[other_slot].update(other.d_rel, scale * other.y_rel, other.v_rel, object_id, now)
      drawn.append((other.d_rel, other.y_rel))
      objects[other_slot] = self._object(object_id, False, d, y, scale)

    return objects.get(slot)
