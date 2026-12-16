"""
CAN FD Hondas with openpilot longitudinal control.

On these cars the radar runs the adaptive cruise. It sends the gas and brake commands, and a handful of other messages
that the brake module, the camera and the dash expect to see. For openpilot to control the speed, it tells the radar to
stop transmitting (a standard diagnostic request) and sends those messages in the radar's place, at the radar's timing.

RadarWatch is the car state's part and tracks what is on the bus. RadarStandIn is the controller's part, with GasBrake
for the gas and brake commands. The lane and the cars the dash draws from the radar's messages are in dash_lane.py and
dash_objects.py.

The cruise can be handed back to the radar with the car parked. openpilot stops talking to the radar and keeps sending
in its place. Once the radar transmits again, openpilot stops sending, and it has to be restarted to take over again.
"""
import math

import numpy as np

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL, make_tester_present_msg, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.carlog import carlog
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.common.pid import PIDController
from opendbc.car.honda import hondacan
from opendbc.car.honda.dash_lane import DashLane
from opendbc.car.honda.dash_objects import DashObjects, leads_from_model
from opendbc.car.isotp_parallel_query import IsoTpParallelQuery

LongCtrlState = structs.CarControl.Actuators.LongControlState

RADAR_ADDR = 0x18DAB0F1

# diagnostic requests, as the single frames they fit in
EXTENDED_SESSION = b'\x02\x10\x03\x00\x00\x00\x00\x00'
STOP_TRANSMITTING = b'\x03\x28\x83\x03\x00\x00\x00\x00'  # communication control: stop receiving and sending, and send no reply
READ_FAULT_CODES = b'\x19\x02\x0f'  # the codes that are failed, pending or confirmed

# The radar sends ACC_CONTROL every 2 control frames. After this many frames without one it has stopped transmitting
RADAR_SILENT_FRAMES = 4
# The camera's steering command is seen on the car's side for as long as the comma's relay is closed. After this many
# frames without one, the relay is open
CAMERA_GONE_FRAMES = 5
# Where the camera was never seen on the car's side, the relay counts as open after this many frames of controls
RELAY_OPEN_CONTROL_FRAMES = 50

# the messages openpilot sends in the radar's place
STAND_IN_MSGS = ("ACC_CONTROL", "ACC_CONTROL_ON", "ACC_HUD", "RADAR_HUD_CANFD", "BOSCH_SUPPLEMENTAL_CANFD", "RADAR_LEAD", "RADAR_LEAD2",
                 "LANE_PATH", "HUD_OBJECTS")

# handing the cruise back to the radar
HAND_BACK_OFF = ""
HAND_BACK_WAITING = "waiting"    # openpilot no longer silences the radar, and sends in its place until the radar returns
HAND_BACK_RETURNED = "returned"  # the radar transmits again, so openpilot sends nothing more in its place or to it


V_CRUISE_UNSET = 255  # km/h, what openpilot reports while it has no set speed


def has_set_speed(hud_control) -> bool:
  """Whether openpilot has a set speed. The dash shows it for as long as there is one, engaged or not"""
  return 0 < hud_control.setSpeed * CV.MS_TO_KPH < V_CRUISE_UNSET - 0.5


class Tick:
  """True for one control frame, a set number of frames after a reference message last arrived"""

  def __init__(self, frames_after: int):
    self.frames_after = frames_after
    self.frames = 0

  def update(self, arrived: bool) -> bool:
    self.frames = 0 if arrived else self.frames + 1
    return self.frames == self.frames_after


class RadarWatch:
  """
  What the car state knows of the radar: whether it is still transmitting, whether the comma's relay has opened, and
  when each of the radar's messages is next due.

  The messages openpilot sends in the radar's place go out at the radar's own timing. Four reference messages keep
  coming while the radar is silenced, and each of the radar's messages has a fixed place after one of them. A frame is
  sent in the control step after the one that read the reference, so each tick comes one frame before the radar's time.
  """

  def __init__(self):
    self.reference_counter = 0

    self.lead_tick = False          # RADAR_LEAD, RADAR_LEAD2: 120 ms after RADAR_REFERENCE (every 200 ms)
    self.supplemental_tick = False  # BOSCH_SUPPLEMENTAL_CANFD: with the next RADAR_TIMING_1HZ
    self.hud_tick = False           # RADAR_HUD_CANFD, ACC_HUD: with the next RADAR_TIMING_10HZ
    self.path_tick = False          # LANE_PATH, HUD_OBJECTS: with the next RADAR_TIMING_50HZ
    self._lead = Tick(11)
    self._supplemental = Tick(99)
    self._hud = Tick(9)
    self._path = Tick(1)

    self.arrived: set[str] = set()  # the radar's messages that arrived in this step
    self.radar_transmitting = False
    self.camera_seen = False
    self.relay_open = False
    self._frames_without_radar = 0
    self._frames_without_camera = 0

  @staticmethod
  def messages() -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """The messages to parse on the powertrain bus and on the radar's own bus"""
    # the radar's and the camera's messages are expected to stop, so the parser doesn't check that they keep arriving
    pt = [(name, math.nan) for name in STAND_IN_MSGS] + [("STEERING_CONTROL", math.nan)]
    radar = [("RADAR_TIMING_1HZ", 0), ("RADAR_TIMING_10HZ", 0), ("RADAR_TIMING_50HZ", 0)]
    return pt, radar

  def update(self, cp, cp_radar) -> None:
    self.reference_counter = cp.vl["RADAR_REFERENCE"]["COUNTER"]
    self.lead_tick = self._lead.update(len(cp.vl_all["RADAR_REFERENCE"]["COUNTER"]) > 0)
    self.supplemental_tick = self._supplemental.update(len(cp_radar.vl_all["RADAR_TIMING_1HZ"]["UNDECODED"]) > 0)
    self.hud_tick = self._hud.update(len(cp_radar.vl_all["RADAR_TIMING_10HZ"]["UNDECODED"]) > 0)
    self.path_tick = self._path.update(len(cp_radar.vl_all["RADAR_TIMING_50HZ"]["UNDECODED"]) > 0)

    # Until it has been quiet for a few frames the radar counts as transmitting, so that openpilot's messages never
    # overlap the radar's own
    self.arrived = {name for name in STAND_IN_MSGS if len(cp.vl_all[name]["COUNTER"]) > 0}
    radar_arrived = "ACC_CONTROL" in self.arrived
    self._frames_without_radar = 0 if radar_arrived else self._frames_without_radar + 1
    self.radar_transmitting = self._frames_without_radar < RADAR_SILENT_FRAMES

    # openpilot's own steering commands are not received back, so one seen here is the camera's. The relay opens when
    # the panda is given the car's safety mode, which is some time after controls start. The only sign that it has
    # opened is that the camera's frames stop arriving
    camera_arrived = len(cp.vl_all["STEERING_CONTROL"]["COUNTER"]) > 0
    self.camera_seen = self.camera_seen or camera_arrived
    self._frames_without_camera = 0 if camera_arrived else self._frames_without_camera + 1
    self.relay_open = self.camera_seen and self._frames_without_camera >= CAMERA_GONE_FRAMES


def fault_codes_reported(supplemental, acc_hud, lkas_hud) -> bool:
  """For the car's own cruise. True if the radar says it holds fault codes, or if the radar or the camera reports a problem"""
  # the first bit of two bytes of the radar's once-a-second message is set for as long as it holds codes
  return bool(int(supplemental["SET_ME_X01"]) & 1 or int(supplemental["SET_ME_X41"]) & 1 or
              acc_hud["BRAKE_SYSTEM_ICON"] or acc_hud["ACC_PROBLEM"] or acc_hud["FCM_PROBLEM"] or
              lkas_hud["LKAS_PROBLEM"] or lkas_hud["RDM_PROBLEM"])


def fault_code_name(code: bytes) -> str:
  return f"{'PCBU'[code[0] >> 6]}{code[0] & 0x3F:02X}{code[1]:02X}-{code[2]:02X}"


def log_radar_fault_codes(can_recv, can_send, bus: int) -> bool:
  """Writes the radar's stored fault codes to the log, each with its status byte. False if the radar gave no answer"""
  try:
    query = IsoTpParallelQuery(can_send, can_recv, bus, [(RADAR_ADDR, None)], [READ_FAULT_CODES], [b'\x59\x02'])
    for dat in query.get_data(0.1).values():
      # one byte, then four per code
      codes = [f"{fault_code_name(dat[i:i + 3])}/{dat[i + 3]:02X}" for i in range(1, len(dat) - 3, 4)]
      carlog.warning(f"the radar's fault codes: {' '.join(codes) or 'none'}")
      return True
  except Exception:
    carlog.exception("exception while reading the radar's fault codes")
  carlog.error("the radar's fault codes were not read")
  return False


def clear_radar_fault_codes(can_recv, can_send, bus: int) -> None:
  """
  Before a drive: clear the radar's own stored fault codes.

  While it is silenced the radar receives nothing from the car either, and it stores fault codes for that. If they were
  left to build up over drives, they could make the radar report a fault once it is back in use. No other module's codes
  are touched.
  """
  carlog.warning("clearing the radar's fault codes")
  for i in range(10):
    try:
      query = IsoTpParallelQuery(can_send, can_recv, bus, [(RADAR_ADDR, None)], [b'\x10\x03'], [b'\x50\x03'])
      for _, _ in query.get_data(0.1).items():
        query = IsoTpParallelQuery(can_send, can_recv, bus, [(RADAR_ADDR, None)], [b'\x14\xff\xff\xff'], [b'\x54'])
        if query.get_data(0.1):
          carlog.warning("the radar's fault codes are cleared")
        else:
          carlog.error("the radar gave no answer to clearing its fault codes")
        return
    except Exception:
      carlog.exception("exception while clearing the radar's fault codes")
    carlog.error(f"clearing the radar's fault codes: retry ({i + 1})")
  carlog.error("the radar's fault codes were not cleared")


class RadarStandIn:
  """
  Silences the radar, keeps it silent, and sends the messages the brake module, the camera and the dash miss without it.

  The radar is silenced from here and not at start-up, and only once the comma's relay is open. From then on the panda
  lets openpilot's commands through, so they can take over within a few frames of the radar's last. With a longer gap
  the brake module reports a cruise fault for the rest of the drive.

  The camera sits behind the open relay and sees nothing openpilot sends to the car's side, so each stand-in message
  is built once and sent to both sides.

  Handing the cruise back: when it is asked for with the car parked, openpilot sends nothing more to the radar, and the
  radar starts transmitting again by itself within seconds. openpilot sends each stand-in message until it sees the
  radar's own. From the radar's first gas and brake command on, the panda lets nothing of openpilot's through, and
  openpilot has to be restarted. If the car leaves Park or the request is withdrawn before that, openpilot silences the
  radar again at once.
  """

  # Control frames from one request to the next while the radar keeps transmitting. The panda starts to check for a
  # radar that still transmits as early as a second after the relay opened, and treats one as a relay fault. With the
  # first request 0.1 s after the relay opened, the third is still in time
  SILENCE_RETRY_FRAMES = 40
  HUD_JUST_ENGAGED_MESSAGES = 30  # 3 s

  def __init__(self, packer, CAN, params):
    self.packer = packer
    self.CAN = CAN
    self.params = params
    self.gas_brake = GasBrake(params)
    self.silence_frame = 0
    self.mux = 0
    self.was_enabled = False
    self.just_engaged_messages = 0
    self.dash_lane = DashLane()
    self.dash_objects = DashObjects()

    self.stand_in_addrs = {name: packer.dbc.name_to_msg[name].address for name in STAND_IN_MSGS}
    # openpilot has asked the radar to be silent, or is keeping it silent. Until the radar is back, openpilot is the cruise
    self.silenced = False
    self.hand_back = HAND_BACK_OFF
    self.hand_back_requested = False
    self.hand_back_began = False
    # a request starts one hand-back. If the hand-back is called off, the request has to be made again
    self.hand_back_spent = False
    self.hand_back_frames = 0  # control frames since openpilot last stopped silencing the radar
    self.silence_again = False
    self.returned: set[int] = set()  # the addresses of the messages the radar is sending again

  def update_hand_back(self, parked: bool, watch: RadarWatch) -> None:
    """Called once per control step, before anything is sent. `parked` means in Park, with nothing of openpilot's engaged"""
    if not self.hand_back_requested:
      self.hand_back_spent = False
    if self.hand_back == HAND_BACK_RETURNED:
      return

    wanted = self.hand_back_requested and parked
    self.hand_back_frames += 1
    if self.hand_back_began and watch.radar_transmitting:
      carlog.warning(f"radar hand-back: the radar transmits again, {self.hand_back_frames * DT_CTRL:.2f} s after it was left to return")
      self.hand_back = HAND_BACK_RETURNED
      self.silenced = False
      self.returned = set(self.stand_in_addrs.values())
    elif self.hand_back == HAND_BACK_WAITING:
      self.returned |= {self.stand_in_addrs[name] for name in watch.arrived}
      if not wanted:
        carlog.warning(f"radar hand-back: called off after {self.hand_back_frames * DT_CTRL:.2f} s, the radar is silenced again")
        self.hand_back = HAND_BACK_OFF
        self.hand_back_spent = True
        self.returned = set()
        self.silence_again = True
        self.silence_frame = 0
    elif wanted and not self.hand_back_spent and not watch.radar_transmitting:
      carlog.warning("radar hand-back: the radar is left to return")
      self.hand_back = HAND_BACK_WAITING
      self.hand_back_began = True
      self.hand_back_frames = 0

  def without_returned(self, can_sends: list[CanData]) -> list[CanData]:
    """Leaves out each stand-in message that the radar is sending itself again"""
    if not self.returned:
      return can_sends
    return [msg for msg in can_sends if msg[0] not in self.returned]

  def radar_requests(self, frame: int, watch: RadarWatch) -> list[CanData]:
    if self.hand_back != HAND_BACK_OFF:
      return []

    # after a hand-back that was called off, the requests don't wait for the radar to transmit, because its session may
    # have run out
    if watch.radar_transmitting or self.silence_again:
      can_sends = []
      # a camera that was never seen on the car's side can't show the relay opening. That happens after a restart on the road
      if watch.relay_open or (not watch.camera_seen and frame >= RELAY_OPEN_CONTROL_FRAMES):
        # first the session, which is the only one the radar accepts the request in, then the request. Both repeat every
        # 0.4 s until the radar is quiet
        if self.silence_frame % self.SILENCE_RETRY_FRAMES == 0:
          can_sends.append(CanData(RADAR_ADDR, EXTENDED_SESSION, self.CAN.pt))
          # a radar that keeps transmitting through three requests is still the car's cruise, whatever was asked of it
          self.silenced = self.silence_frame < 3 * self.SILENCE_RETRY_FRAMES
        elif self.silence_frame % self.SILENCE_RETRY_FRAMES == 5:
          can_sends.append(CanData(RADAR_ADDR, STOP_TRANSMITTING, self.CAN.pt))
          self.silence_again = False
        self.silence_frame += 1
      return can_sends

    # the radar stays silent for as long as it hears from the tester
    self.silenced = True
    if frame % 10 == 0:
      return [make_tester_present_msg(RADAR_ADDR, self.CAN.pt, suppress_response=True)]
    return []

  def next_mux(self) -> int:
    # The multiplexer of LANE_PATH and HUD_OBJECTS runs 1-10, 17-26, 33-42, 49-58. It steps once per tick, so the
    # sequence has no holes when a tick is missed
    if self.mux >= 58:
      self.mux = 1
    elif self.mux % 16 == 10:
      self.mux += 7
    else:
      self.mux += 1
    return self.mux

  def messages(self, enabled: bool, watch: RadarWatch) -> list[CanData]:
    """The radar's ACC state for the dash, its supplemental message and its lead messages, each when due"""
    if enabled and not self.was_enabled:
      self.just_engaged_messages = self.HUD_JUST_ENGAGED_MESSAGES
    self.was_enabled = enabled

    msgs = []
    if watch.hud_tick:
      msgs.append(hondacan.create_radar_hud_canfd(self.packer, self.CAN.pt, enabled, self.just_engaged_messages > 0))
      self.just_engaged_messages = max(self.just_engaged_messages - 1, 0)
    if watch.supplemental_tick:
      msgs.append(hondacan.create_bosch_supplemental_canfd(self.packer, self.CAN.pt, self.params.BOSCH_SUPPLEMENTAL_CANFD))
    if watch.path_tick:
      self.next_mux()
    if watch.lead_tick:
      lane = self.dash_lane
      msgs.extend(hondacan.create_radar_lead_canfd(self.packer, self.CAN.pt, watch.reference_counter,
                                                   lane.length, lane.left_line, lane.right_line))
    return [CanData(addr, dat, bus) for addr, dat, _ in msgs for bus in (self.CAN.pt, self.CAN.camera)]

  def dash_messages(self, model, v_ego: float, now: float) -> list[CanData]:
    """One frame of the lane and one of the cars the dash draws, from the driving model, for the current multiplexer"""
    self.dash_lane.update(model, v_ego)
    hud_object = self.dash_objects.update(leads_from_model(model, v_ego), (self.mux - 1) % 16, now)
    msgs = [hondacan.create_lane_path(self.packer, self.CAN.pt, self.mux, self.dash_lane.offsets),
            hondacan.create_hud_object(self.packer, self.CAN.pt, self.mux, hud_object)]
    return msgs + [CanData(addr, dat, self.CAN.camera) for addr, dat, _ in msgs]


# Deceleration from air resistance by speed, m/s^2
WIND_BRAKE_BP = [0.0, 13.4, 22.4, 31.3, 40.2]
WIND_BRAKE_V = [0.000, 0.049, 0.136, 0.267, 0.441]

GAS_FORCE_MAX = 2.0   # m/s^2, the pedal force the largest gas command stands for
GAS_STEP_MAX = 60     # the gas command rises by no more than this per message, as the radar's does

# the larger, the slower a learned value moves
GAS_LEARN_SPEED = 50
WIND_LEARN_SPEED = 1000

# the names the learned values are saved under
GAS_OFFSET = "HondaGasAlphaParams"
GAS_FACTOR = "HondaGasFactorParams"
WIND_FACTOR = "HondaWindFactorParams"
LEARNED_DEFAULTS = {GAS_OFFSET: 0.0, GAS_FACTOR: 1.0, WIND_FACTOR: 1.0}
LEARNED_LIMITS = {GAS_OFFSET: (0.0, 0.4), GAS_FACTOR: (0.01, 3.0), WIND_FACTOR: (0.1, 3.0)}


class GasBrake:
  """
  Turns the acceleration openpilot asks for into the radar's gas and brake commands. Runs at the rate of ACC_CONTROL.

  The brake module follows the acceleration command by itself. The engine needs a gas command, so the acceleration is
  turned into a pedal force first: the requested acceleration, plus what it takes to hold speed against air resistance
  and the slope, plus an offset. Three values of that conversion are learned from how the car responds and are kept
  between drives: the offset, a factor on the whole force, and a factor on the air resistance.
  """

  def __init__(self, params):
    self.params = params
    self.learned = dict(LEARNED_DEFAULTS)
    self.gas_factor_below_max = self.learned[GAS_FACTOR]
    self.wind_factor_below_max = self.wind_factor_before_brake = self.learned[WIND_FACTOR]

    # extra braking at low speed, where the car slows less than asked for
    self.low_speed_brake = PIDController(k_p=0.0, k_i=1.0, pos_limit=0.0, neg_limit=-2.0, rate=50)

    self.pitch = 0.0
    self.accel = 0.0
    self.gas = 0.0
    self.gas_force = 0.0
    self.last_target_accel = 0.0
    self.stopping_counter = 0

  def set_learned(self, values: dict[str, float]) -> None:
    # a saved value is clipped to the limits the learning itself keeps to
    for name, limits in LEARNED_LIMITS.items():
      value = values.get(name)
      if value is not None and math.isfinite(value):
        self.learned[name] = float(np.clip(value, *limits))
    self.gas_factor_below_max = self.learned[GAS_FACTOR]
    self.wind_factor_below_max = self.wind_factor_before_brake = self.learned[WIND_FACTOR]

  def update(self, CC, CS, frame: int) -> None:
    if len(CC.orientationNED) == 3:
      self.pitch = CC.orientationNED[1]
    if frame % 2 != 0:
      return

    actuators = CC.actuators
    v_ego, a_ego = CS.out.vEgo, CS.out.aEgo
    accel = actuators.accel if CC.longActive else 0.0

    hill_brake = math.sin(self.pitch) * ACCELERATION_DUE_TO_GRAVITY
    wind_brake = np.interp(v_ego, WIND_BRAKE_BP, WIND_BRAKE_V)

    # *** acceleration command ***
    if not CC.longActive:
      # openpilot is asking nothing of the car, so no extra braking builds up for the next engagement
      self.low_speed_brake.reset()
      target_accel = accel
    elif accel < 1e-3 and v_ego < 3.0 and not (-1e-3 < v_ego < 1e-3):
      target_accel = min(accel, accel + self.low_speed_brake.update(error=accel - a_ego, speed=v_ego))
    else:
      # release the extra braking at 1 m/s^2 per second
      if self.low_speed_brake.i < 0.0:
        self.low_speed_brake.i = min(0.0, self.low_speed_brake.i + 0.02)
      else:
        self.low_speed_brake.reset()
      target_accel = min(accel, accel + self.low_speed_brake.i)

    stopping = actuators.longControlState == LongCtrlState.stopping
    if stopping:
      # braking builds up by no more than 0.1 m/s^2 per second
      target_accel = max(target_accel, self.last_target_accel - 0.002)
    self.last_target_accel = target_accel
    self.accel = float(np.clip(target_accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))

    # *** gas command ***
    self.gas_force = target_accel + wind_brake * self.learned[WIND_FACTOR] + hill_brake + self.learned[GAS_OFFSET]
    if actuators.longControlState == LongCtrlState.pid and not CS.out.gasPressed:
      self.learn(accel - a_ego, wind_brake, CS)

    gas = float(np.interp(self.gas_force * self.learned[GAS_FACTOR], [0.0, GAS_FORCE_MAX], self.params.BOSCH_GAS_LOOKUP_V))
    self.gas = min(gas, max(GAS_STEP_MAX, self.gas + GAS_STEP_MAX))

    self.stopping_counter = self.stopping_counter + 1 if stopping and self.accel <= 0.0 else 0

  def learn(self, error: float, wind_brake: float, CS) -> None:
    """One step of the three learned values, from the difference between the acceleration asked for and the car's"""
    learned = self.learned
    if error != 0.0 and self.gas_force > 0:
      learned[GAS_FACTOR] = float(np.clip(learned[GAS_FACTOR] + error / GAS_LEARN_SPEED * self.gas_force, *LEARNED_LIMITS[GAS_FACTOR]))
    if -0.5 < self.gas_force - learned[GAS_OFFSET] < 0.1 and CS.out.vEgo > 1.0:
      learned[GAS_OFFSET] = float(np.clip(learned[GAS_OFFSET] + error / GAS_LEARN_SPEED / 10.0, *LEARNED_LIMITS[GAS_OFFSET]))
    if error != 0.0 and not CS.out.brakePressed and CS.out.vEgo > 0.0:
      step = 1 + wind_brake / WIND_LEARN_SPEED
      learned[WIND_FACTOR] = float(np.clip(learned[WIND_FACTOR] * (step if error > 0 else 1.0 / step), *LEARNED_LIMITS[WIND_FACTOR]))

    # while braking the air resistance factor may rise but not fall
    if self.gas_force <= 0.0:
      learned[WIND_FACTOR] = max(learned[WIND_FACTOR], self.wind_factor_before_brake)
    else:
      self.wind_factor_before_brake = learned[WIND_FACTOR]
    # at full pedal force neither factor may rise, because more can't be asked of the engine
    if self.gas_force >= self.params.BOSCH_ACCEL_MAX:
      learned[GAS_FACTOR] = min(learned[GAS_FACTOR], self.gas_factor_below_max)
      learned[WIND_FACTOR] = min(learned[WIND_FACTOR], self.wind_factor_below_max)
    else:
      self.gas_factor_below_max = learned[GAS_FACTOR]
      self.wind_factor_below_max = learned[WIND_FACTOR]
