import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, rate_limit, make_tester_present_msg, structs
from opendbc.car.honda import hondacan
from opendbc.car.honda.camera_buttons import CameraButtons
from opendbc.car.honda.canfd_long import GAS_FACTOR, GAS_OFFSET, WIND_FACTOR, RadarStandIn, has_set_speed
from opendbc.car.honda.values import CAR, CruiseButtons, HondaFlags, CarControllerParams
from opendbc.car.interfaces import CarControllerBase

from opendbc.sunnypilot.car.honda.mads import MadsCarController
from opendbc.sunnypilot.car.honda.gas_interceptor import GasInterceptorCarController
from opendbc.sunnypilot.car.honda.icbm import IntelligentCruiseButtonManagementInterface
from opendbc.sunnypilot.car.honda.eps_mod import EpsModCarController

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState

# CAN FD dash: a change of what it shows for steering is announced for this many LKAS_HUD messages (3 s at 10 Hz)
HUD_STATE_CHANGE_FRAMES = 30


def compute_gb_honda_bosch(accel, speed):
  # TODO returns 0s, is unused
  return 0.0, 0.0


def compute_gb_honda_nidec(accel, speed):
  creep_brake = 0.0
  creep_speed = 2.3
  creep_brake_value = 0.15
  if speed < creep_speed:
    creep_brake = (creep_speed - speed) / creep_speed * creep_brake_value
  gb = float(accel) / 4.8 - creep_brake
  return np.clip(gb, 0.0, 1.0), np.clip(-gb, 0.0, 1.0)


def compute_gas_brake(accel, speed, CP):
  if CP.flags & HondaFlags.BOSCH:
    return compute_gb_honda_bosch(accel, speed)
  else:
    return compute_gb_honda_nidec(accel, speed)


# TODO not clear this does anything useful
def actuator_hysteresis(brake, braking, brake_steady):
  # hyst params
  brake_hyst_on = 0.02    # to activate brakes exceed this value
  brake_hyst_off = 0.005  # to deactivate brakes below this value
  brake_hyst_gap = 0.01   # don't change brake command for small oscillations within this value

  # *** hysteresis logic to avoid brake blinking. go above 0.1 to trigger
  if (brake < brake_hyst_on and not braking) or brake < brake_hyst_off:
    brake = 0.
  braking = brake > 0.

  # for small brake oscillations within brake_hyst_gap, don't change the brake command
  if brake == 0.:
    brake_steady = 0.
  elif brake > brake_steady + brake_hyst_gap:
    brake_steady = brake - brake_hyst_gap
  elif brake < brake_steady - brake_hyst_gap:
    brake_steady = brake + brake_hyst_gap
  brake = brake_steady

  return brake, braking, brake_steady


def brake_pump_hysteresis(apply_brake, apply_brake_last, last_pump_ts, ts):
  pump_on = False

  # reset pump timer if:
  # - there is an increment in brake request
  # - we are applying steady state brakes and we haven't been running the pump
  #   for more than 20s (to prevent pressure bleeding)
  if apply_brake > apply_brake_last or (ts - last_pump_ts > 20. and apply_brake > 0):
    last_pump_ts = ts

  # once the pump is on, run it for at least 0.2s
  if ts - last_pump_ts < 0.2 and apply_brake > 0:
    pump_on = True

  return pump_on, last_pump_ts


def process_hud_alert(hud_alert):
  alert_fcw = False
  alert_steer_required = False

  # Make sure FCW is prioritized over steering required
  # TODO: implement separate available LDW alert
  if hud_alert == VisualAlert.fcw:
    alert_fcw = True
  elif hud_alert in (VisualAlert.steerRequired, VisualAlert.ldw):
    alert_steer_required = True

  return alert_fcw, alert_steer_required


class CarController(CarControllerBase, MadsCarController, GasInterceptorCarController, IntelligentCruiseButtonManagementInterface,
                    EpsModCarController):
  def __init__(self, dbc_names, CP, CP_SP):
    CarControllerBase.__init__(self, dbc_names, CP, CP_SP)
    MadsCarController.__init__(self)
    GasInterceptorCarController.__init__(self, CP, CP_SP)
    IntelligentCruiseButtonManagementInterface.__init__(self, CP, CP_SP)
    EpsModCarController.__init__(self, CP, CP_SP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self.CAN = hondacan.CanBus(CP)
    self.tja_control = bool(CP.flags & HondaFlags.BOSCH_TJA_CONTROL)
    self.camera_buttons = CameraButtons(dbc_names[Bus.pt], self.CAN) if CP.flags & HondaFlags.BOSCH_CANFD else None
    # CAN FD with openpilot longitudinal: openpilot in the place of the radar, which is silenced
    canfd_long = bool(CP.flags & HondaFlags.BOSCH_CANFD) and CP.openpilotLongitudinalControl
    self.radar_stand_in = RadarStandIn(self.packer, self.CAN, self.params) if canfd_long else None

    self.braking = False
    self.brake_steady = 0.
    self.brake_last = 0.
    self.apply_brake_last = 0
    self.last_pump_ts = 0.
    self.stopping_counter = 0

    self.accel = 0.0
    self.speed = 0.0
    self.gas = 0.0
    self.brake = 0.0
    self.last_torque = 0.0

    # CAN FD dash: what it last showed for steering, and how many more LKAS_HUD messages announce a change
    self.hud_steering_shown: bool | None = None
    self.hud_state_change_frames = 0

  def update(self, CC, CC_SP, CS, now_nanos):
    MadsCarController.update_mads(self, self.CP, CC, CC_SP)
    actuators = CC.actuators
    hud_control = CC.hudControl
    hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if hud_control.speedVisible else 255
    pcm_cancel_cmd = CC.cruiseControl.cancel

    radar_stand_in = self.radar_stand_in
    if radar_stand_in is not None:
      # the car state uses these two to hold the speed through a stop
      CS.long_active = bool(CC.longActive)
      CS.plan_accel = float(actuators.accel)
      # the set speed shows for as long as openpilot has one
      hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if has_set_speed(hud_control) else 255
      radar_stand_in.gas_brake.update(CC, CS, self.frame)

    if CC.longActive:
      accel = actuators.accel
      gas, brake = compute_gas_brake(actuators.accel, CS.out.vEgo, self.CP)
    else:
      accel = 0.0
      gas, brake = 0.0, 0.0

    # *** rate limit steer ***
    limited_torque = rate_limit(actuators.torque, self.last_torque, -self.params.STEER_DELTA_DOWN * DT_CTRL,
                                self.params.STEER_DELTA_UP * DT_CTRL)
    # While the power steering isn't acting on commands, none of the command has reached the wheel. The next one starts
    # from zero, so the torque ramps in when the power steering takes over again
    self.last_torque = limited_torque if CS.steer_control_active else 0.0

    # *** apply brake hysteresis ***
    pre_limit_brake, self.braking, self.brake_steady = actuator_hysteresis(brake, self.braking, self.brake_steady)

    # *** rate limit after the enable check ***
    self.brake_last = rate_limit(pre_limit_brake, self.brake_last, -2., DT_CTRL)

    # vehicle hud display, wait for one update from 10Hz 0x304 msg
    alert_fcw, alert_steer_required = process_hud_alert(hud_control.visualAlert)

    # **** process the car messages ****

    # steer torque is converted back to CAN reference (positive when steering right)
    apply_torque = int(np.clip(-limited_torque, -1.0, 1.0) * self.params.STEER_MAX)
    if self.eps_mod_lookup is not None:
      apply_torque = EpsModCarController.get_apply_torque(self, limited_torque)

    # Send CAN commands
    can_sends = []

    if radar_stand_in is not None:
      parked = CS.out.gearShifter == structs.CarState.GearShifter.park and not CC.enabled and not CC.latActive
      radar_stand_in.update_hand_back(parked, CS.radar_watch)
      # the stand-in silences the radar, then keeps it silent and sends what the car misses without it
      can_sends.extend(radar_stand_in.radar_requests(self.frame, CS.radar_watch))
      if not CS.radar_watch.radar_transmitting:
        can_sends.extend(radar_stand_in.messages(CC.enabled, CS.radar_watch))
    # tester present - w/ no response (keeps radar disabled)
    elif self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & HondaFlags.BOSCH_RADARLESS) and self.CP.openpilotLongitudinalControl:
      if self.frame % 10 == 0:
        can_sends.append(make_tester_present_msg(0x18DAB0F1, 1, suppress_response=True))

    # Send steering command.
    can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_torque, CC.latActive, self.tja_control))

    # wind brake from air resistance decel at high speed
    wind_brake = np.interp(CS.out.vEgo, [0.0, 2.3, 35.0], [0.001, 0.002, 0.15])
    # all of this is only relevant for HONDA NIDEC
    max_accel = np.interp(CS.out.vEgo, self.params.NIDEC_MAX_ACCEL_BP, self.params.NIDEC_MAX_ACCEL_V)
    # TODO this 1.44 is just to maintain previous behavior
    pcm_speed_BP = [-wind_brake,
                    -wind_brake * (3 / 4),
                    0.0,
                    0.5]
    # The Honda ODYSSEY seems to have different PCM_ACCEL
    # msgs, is it other cars too?
    if self.CP_SP.enableGasInterceptor or not CC.longActive:
      pcm_speed = 0.0
      pcm_accel = int(0.0)
    elif self.CP.flags & HondaFlags.NIDEC_ALT_PCM_ACCEL:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 3.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 0.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(1.0 * self.params.NIDEC_GAS_MAX)
    else:
      pcm_speed_V = [0.0,
                     np.clip(CS.out.vEgo - 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 2.0, 0.0, 100.0),
                     np.clip(CS.out.vEgo + 5.0, 0.0, 100.0)]
      pcm_speed = float(np.interp(gas - brake, pcm_speed_BP, pcm_speed_V))
      pcm_accel = int(np.clip((accel / 1.44) / max_accel, 0.0, 1.0) * self.params.NIDEC_GAS_MAX)

    if not self.CP.openpilotLongitudinalControl:
      if self.frame % 2 == 0 and not (self.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
        can_sends.append(hondacan.create_bosch_supplemental_1(self.packer, self.CAN))
      # If using stock ACC, spam cancel command to kill gas when OP disengages.
      if pcm_cancel_cmd:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.CANCEL, self.CP, CS.scm_ambient_light))
      elif CC.cruiseControl.resume:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.RES_ACCEL, self.CP, CS.scm_ambient_light))

    else:
      # Send gas and brake commands.
      if self.frame % 2 == 0:
        ts = self.frame * DT_CTRL

        if radar_stand_in is not None:
          gas_brake = radar_stand_in.gas_brake
          self.accel = gas_brake.accel if CC.longActive else 0.0
          # never while the radar sends its own
          if not CS.radar_watch.radar_transmitting:
            can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, gas_brake.gas,
                                                          gas_brake.stopping_counter, self.CP, gas_brake.gas_force))
        elif self.CP.flags & HondaFlags.BOSCH:
          self.accel = float(np.clip(accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
          self.gas = float(np.interp(accel, self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))

          stopping = actuators.longControlState == LongCtrlState.stopping
          self.stopping_counter = self.stopping_counter + 1 if stopping else 0
          can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, self.gas,
                                                        self.stopping_counter, self.CP))
        else:
          apply_brake = np.clip(self.brake_last - wind_brake, 0.0, 1.0)
          apply_brake = int(np.clip(apply_brake * self.params.NIDEC_BRAKE_MAX, 0, self.params.NIDEC_BRAKE_MAX - 1))
          pump_on, self.last_pump_ts = brake_pump_hysteresis(apply_brake, self.apply_brake_last, self.last_pump_ts, ts)

          pcm_override = True
          can_sends.append(hondacan.create_brake_command(self.packer, self.CAN, apply_brake, pump_on,
                                                         pcm_override, pcm_cancel_cmd, alert_fcw,
                                                         CS.stock_brake, self.CP_SP))
          self.apply_brake_last = apply_brake
          self.brake = apply_brake / self.params.NIDEC_BRAKE_MAX

          can_sends.extend(GasInterceptorCarController.update_gas_interceptor(self, CC, CS, gas, brake, wind_brake, self.packer, self.frame))

    # CAN FD: the radar's ACC_HUD, at the radar's timing
    if radar_stand_in is not None and CS.radar_watch.hud_tick and not CS.radar_watch.radar_transmitting:
      can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_accel,
                                               hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud))

    # Send dashboard UI commands.
    if self.frame % 10 == 0:
      if self.CP.openpilotLongitudinalControl and radar_stand_in is None:
        # On Nidec, this also controls longitudinal positive acceleration
        can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_accel,
                                                 hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud))

      steering_available = CS.out.cruiseState.available and CS.out.vEgo > max(self.params.STEER_GLOBAL_MIN_SPEED, self.CP.minSteerSpeed)
      dashed_lanes = self.dashed_lanes
      steer_maxed = False
      if self.CP.flags & HondaFlags.BOSCH_CANFD:
        # dashed while lane keeping is switched on, solid only while a steering command below the limit is being sent
        dashed_lanes = CC_SP.mads.enabled if CC_SP.mads.available else hud_control.lanesVisible
        steer_maxed = abs(apply_torque) >= self.params.STEER_MAX
        steering_shown = CC.latActive and not steer_maxed
        if steering_shown != self.hud_steering_shown:
          self.hud_steering_shown = steering_shown
          self.hud_state_change_frames = HUD_STATE_CHANGE_FRAMES
      can_sends.extend(hondacan.create_lkas_hud(self.packer, self.CAN.lkas, self.CP, hud_control, CC.latActive,
                                                steering_available, alert_steer_required, CS.lkas_hud, dashed_lanes,
                                                steer_maxed, self.hud_state_change_frames > 0, CS.out.steerFaultPermanent))
      self.hud_state_change_frames = max(0, self.hud_state_change_frames - 1)

      if self.CP.openpilotLongitudinalControl:
        # TODO: combining with create_acc_hud block above will change message order and will need replay logs regenerated
        if self.CP.flags & HondaFlags.BOSCH and not (self.CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
          can_sends.append(hondacan.create_radar_hud(self.packer, self.CAN.pt))
        if self.CP.carFingerprint == CAR.HONDA_CIVIC_BOSCH:
          can_sends.append(hondacan.create_legacy_brake_command(self.packer, self.CAN.pt))
        if not (self.CP.flags & HondaFlags.BOSCH):
          self.speed = pcm_speed
          if not self.CP_SP.enableGasInterceptor:
            self.gas = pcm_accel / self.params.NIDEC_GAS_MAX

    # CAN FD: the lane and the cars on the dash, at the radar's timing
    if radar_stand_in is not None and CS.radar_watch.path_tick and not CS.radar_watch.radar_transmitting:
      can_sends.extend(radar_stand_in.dash_messages(self.model, CS.out.vEgo, now_nanos * 1e-9))

    # Intelligent Cruise Button Management
    can_sends.extend(IntelligentCruiseButtonManagementInterface.update_icbm(self, CC_SP, self.packer, self.frame,
                                                                       self.last_button_frame, self.CAN, CS.scm_ambient_light))

    # CAN FD: the camera's copy of the steering wheel buttons, with openpilot's own LKAS press only while engaged
    if self.camera_buttons is not None:
      engaged = CC.enabled and not pcm_cancel_cmd and not CC.cruiseControl.resume
      can_sends.extend(self.camera_buttons.update(self.frame, CS, engaged))

    if radar_stand_in is not None:
      can_sends = radar_stand_in.without_returned(can_sends)

    new_actuators = actuators.as_builder()
    new_actuators.speed = self.speed
    new_actuators.accel = self.accel
    new_actuators.gas = self.gas
    new_actuators.brake = self.brake
    new_actuators.torque = self.last_torque
    new_actuators.torqueOutputCan = apply_torque
    if radar_stand_in is not None:
      # the learned values, for the log
      learned = radar_stand_in.gas_brake.learned
      new_actuators.speed = learned[GAS_OFFSET]
      new_actuators.gas = learned[GAS_FACTOR]
      new_actuators.brake = learned[WIND_FACTOR]

    self.frame += 1
    return new_actuators, can_sends
