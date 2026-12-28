from opendbc.car import CanBusBase
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.values import (HondaFlags, HONDA_BOSCH_ALT_RADAR, CarControllerParams)
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP

# CAN bus layout with relay
# 0 = ACC-CAN - radar side
# 1 = F-CAN B - powertrain
# 2 = ACC-CAN - camera side
# 3 = F-CAN A - OBDII port


class CanBus(CanBusBase):
  def __init__(self, CP=None, fingerprint=None) -> None:
    # use fingerprint if specified
    super().__init__(CP if fingerprint is None else None, fingerprint)

    # powertrain bus is split instead of radar on radarless and CAN FD Bosch
    if CP is not None and CP.flags & HondaFlags.BOSCH and not (CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD)):
      self._pt, self._radar = self.offset + 1, self.offset
      # normally steering commands are sent to radar, which forwards them to powertrain bus
      # when radar is disabled, steering commands are sent directly to powertrain bus
      self._lkas = self._pt if CP.openpilotLongitudinalControl else self._radar
    else:
      self._pt, self._radar, self._lkas = self.offset, self.offset + 1, self.offset

  @property
  def pt(self) -> int:
    return self._pt

  @property
  def radar(self) -> int:
    return self._radar

  @property
  def camera(self) -> int:
    return self.offset + 2

  @property
  def lkas(self) -> int:
    return self._lkas

  # B-CAN is forwarded to ACC-CAN radar side (CAN 0 on fake ethernet port)
  @property
  def body(self) -> int:
    return self.offset


def create_brake_command(packer, CAN, apply_brake, pump_on, pcm_override, pcm_cancel_cmd, fcw, stock_brake, CP_SP):
  # TODO: do we loose pressure if we keep pump off for long?
  brakelights = apply_brake > 0
  brake_rq = apply_brake > 0
  pcm_fault_cmd = False

  values = {
    "CRUISE_OVERRIDE": pcm_override,
    "CRUISE_FAULT_CMD": pcm_fault_cmd,
    "CRUISE_CANCEL_CMD": pcm_cancel_cmd,
    "COMPUTER_BRAKE_REQUEST": brake_rq,
    "SET_ME_1": 1,
    "BRAKE_LIGHTS": brakelights,
    "CHIME": stock_brake["CHIME"] if fcw else 0,  # send the chime for stock fcw
    "FCW": fcw << 1,  # TODO: Why are there two bits for fcw?
    "AEB_REQ_1": 0,
    "AEB_REQ_2": 0,
    "AEB_STATUS": 0,
  }

  if CP_SP.flags & HondaFlagsSP.NIDEC_HYBRID:
    values["COMPUTER_BRAKE_HYBRID"] = apply_brake
    values["BRAKE_PUMP_REQUEST_HYBRID"] = apply_brake > 0
  else:
    values["COMPUTER_BRAKE"] = apply_brake
    values["BRAKE_PUMP_REQUEST"] = pump_on

  return packer.make_can_msg("BRAKE_COMMAND", CAN.pt, values)


def create_acc_commands(packer, CAN, enabled, active, accel, gas, stopping_counter, CP, gas_force=None):
  commands = []
  min_gas_accel = CarControllerParams.BOSCH_GAS_LOOKUP_BP[0]
  # when a pedal force is given, its sign decides between gas and brake. Otherwise the acceleration does
  gas_wanted = accel > min_gas_accel if gas_force is None else gas_force > 0
  brake_wanted = accel < min_gas_accel if gas_force is None else gas_force < 0

  control_on = 5 if enabled else 0
  gas_command = gas if active and gas_wanted else -30000
  accel_command = accel if active else 0
  braking = 1 if active and brake_wanted else 0
  standstill = 1 if active and stopping_counter > 0 else 0
  standstill_release = 1 if active and stopping_counter == 0 else 0

  # common ACC_CONTROL values
  acc_control_values = {
    'ACCEL_COMMAND': accel_command,
    'STANDSTILL': standstill,
  }

  if CP.flags & HondaFlags.BOSCH_RADARLESS:
    acc_control_values.update({
      "CONTROL_ON": enabled,
      "IDLESTOP_ALLOW": stopping_counter > 200,  # allow idle stop after 4 seconds (50 Hz)
    })
  else:
    acc_control_values.update({
      # setting CONTROL_ON causes car to set POWERTRAIN_DATA->ACC_STATUS = 1
      "CONTROL_ON": control_on,
      "GAS_COMMAND": gas_command,  # used for gas
      "BRAKE_LIGHTS": braking,
      "BRAKE_REQUEST": braking,
      "STANDSTILL_RELEASE": standstill_release,
    })
    acc_control_on_values = {
      "SET_TO_3": 0x03,
      "CONTROL_ON": enabled,
      "SET_TO_FF": 0xff,
      "SET_TO_75": 0x75,
      "SET_TO_30": 0x30,
    }
    commands.append(packer.make_can_msg("ACC_CONTROL_ON", CAN.pt, acc_control_on_values))

  commands.append(packer.make_can_msg("ACC_CONTROL", CAN.pt, acc_control_values))
  return commands


def create_steering_control(packer, CAN, apply_torque, lkas_active, tja_control):
  values = {
    "STEER_TORQUE": apply_torque if lkas_active else 0,
    "STEER_TORQUE_REQUEST": lkas_active,
  }

  if tja_control:
    values["STEER_DOWN_TO_ZERO"] = lkas_active

  return packer.make_can_msg("STEERING_CONTROL", CAN.lkas, values)


def create_bosch_supplemental_1(packer, CAN):
  # non-active params
  values = {
    "SET_ME_X04": 0x04,
    "SET_ME_X80": 0x80,
    "SET_ME_X10": 0x10,
  }
  return packer.make_can_msg("BOSCH_SUPPLEMENTAL_1", CAN.lkas, values)


def create_acc_hud(packer, bus, CP, enabled, pcm_speed, pcm_accel, hud_control, hud_v_cruise, is_metric, acc_hud):
  acc_hud_values = {
    'CRUISE_SPEED': hud_v_cruise,
    'ENABLE_MINI_CAR': 1 if enabled else 0,
    # only moves the lead car without ACC_ON
    'HUD_DISTANCE': hud_control.leadDistanceBars,  # wraps to 0 at 4 bars
    'IMPERIAL_UNIT': int(not is_metric),
    'HUD_LEAD': 2 if enabled and hud_control.leadVisible else 1 if enabled else 0,
    'SET_ME_X01_2': 1,
  }

  if CP.flags & HondaFlags.BOSCH_CANFD:
    acc_hud_values['SET_ME_X01'] = int(enabled)
    acc_hud_values['SET_ME_X01_2'] = int(enabled)

  if CP.flags & HondaFlags.BOSCH:
    acc_hud_values['ACC_ON'] = int(enabled)
    acc_hud_values['FCM_OFF'] = 1
    acc_hud_values['FCM_OFF_2'] = 1
  else:
    # Shows the distance bars, TODO: stock camera shows updates temporarily while disabled
    acc_hud_values['ACC_ON'] = int(enabled)
    acc_hud_values['PCM_SPEED'] = pcm_speed * CV.MS_TO_KPH
    acc_hud_values['PCM_GAS'] = pcm_accel
    acc_hud_values['SET_ME_X01'] = 1
    acc_hud_values['FCM_OFF'] = acc_hud['FCM_OFF']
    acc_hud_values['FCM_OFF_2'] = acc_hud['FCM_OFF_2']
    acc_hud_values['FCM_PROBLEM'] = acc_hud['FCM_PROBLEM']
    acc_hud_values['ICONS'] = acc_hud['ICONS']

  return packer.make_can_msg("ACC_HUD", bus, acc_hud_values)


def create_lkas_hud(packer, bus, CP, hud_control, lat_active, steering_available, alert_steer_required, lkas_hud, dashed_lanes,
                    steer_maxed=False, state_change=True, steer_fault=False):
  commands = []

  lkas_hud_values = {
    'LKAS_READY': 1,
    'LKAS_STATE_CHANGE': 1,
    'STEERING_REQUIRED': alert_steer_required,
    'SOLID_LANES': lat_active,
    'DASHED_LANES': dashed_lanes,
    'BEEP': 0,
  }

  if CP.flags & (HondaFlags.BOSCH_RADARLESS | HondaFlags.BOSCH_CANFD):
    lkas_hud_values['LANE_LINES'] = 3
    lkas_hud_values['DASHED_LANES'] = lat_active

    # car likely needs to see LKAS_PROBLEM fall within a specific time frame, so forward from camera
    # TODO: needed for Bosch CAN FD?
    if CP.flags & HondaFlags.BOSCH_RADARLESS:
      lkas_hud_values['LKAS_PROBLEM'] = lkas_hud['LKAS_PROBLEM']

  if CP.flags & HondaFlags.BOSCH_CANFD:
    # The dash shows lane keeping as switched on (dashed) and as steering (solid) separately, so the driver can see when
    # it is on but not steering, which includes a steering command at its limit. Each change is announced by a pulse of
    # LKAS_STATE_CHANGE instead of holding it high.
    lkas_hud_values['SOLID_LANES'] = lat_active and not steer_maxed
    lkas_hud_values['DASHED_LANES'] = dashed_lanes
    lkas_hud_values['LKAS_STATE_CHANGE'] = state_change
    lkas_hud_values['LKAS_PROBLEM'] = steer_fault

  if not (CP.flags & HondaFlags.BOSCH_EXT_HUD):
    lkas_hud_values['RDM_OFF'] = 1
    lkas_hud_values['LANE_ASSIST_BEEP_OFF'] = 1

  # New HUD concept for selected Bosch cars, overwrites some of the above
  # TODO: make global across all Honda if feedback is favorable
  if CP.carFingerprint in HONDA_BOSCH_ALT_RADAR:
    lkas_hud_values['DASHED_LANES'] = steering_available and lat_active
    lkas_hud_values['SOLID_LANES'] = lat_active

  if CP.flags & HondaFlags.BOSCH_EXT_HUD and not CP.openpilotLongitudinalControl:
    commands.append(packer.make_can_msg('LKAS_HUD_A', bus, lkas_hud_values))
    commands.append(packer.make_can_msg('LKAS_HUD_B', bus, lkas_hud_values))
  else:
    commands.append(packer.make_can_msg('LKAS_HUD', bus, lkas_hud_values))

  return commands


def create_radar_hud(packer, bus):
  radar_hud_values = {
    'CMBS_OFF': 0x01,
    'SET_TO_1': 0x01,
  }

  return packer.make_can_msg('RADAR_HUD', bus, radar_hud_values)


def create_legacy_brake_command(packer, bus):
  return packer.make_can_msg("LEGACY_BRAKE_COMMAND", bus, {})


# CAN FD: the messages openpilot sends in the radar's place while the radar is silenced

def create_radar_hud_canfd(packer, bus, acc_on, just_engaged):
  values = {
    'ACC_ON': acc_on,
    # the radar raises this for a few seconds after ACC engages or resumes, never for a whole engagement
    'CMBS_ENABLED_MAYBE': acc_on and just_engaged,
    'SET_ME_X01': 1,
    'SET_ME_X01_2': 1,
  }
  return packer.make_can_msg("RADAR_HUD_CANFD", bus, values)


def create_bosch_supplemental_canfd(packer, bus, content):
  values = {
    'SET_ME_X01': content[0],
    'SET_ME_X41': content[1],
  }
  return packer.make_can_msg("BOSCH_SUPPLEMENTAL_CANFD", bus, values)


def create_radar_lead_canfd(packer, bus, reference_counter, lane_path_length, left_lane, right_lane):
  # no lead car is reported in these, because openpilot does its own following. They carry what the dash needs to draw
  # the lane
  radar_lead_values = {
    'CNTR_REF': reference_counter,
    'SET_ME_X01': 1,
    'TARGET_SPEED_MAYBE': 140,
    'LEFT_LANE': 3 if left_lane else 0,
    'RIGHT_LANE': 3 if right_lane else 0,
    'LANE_PATH_LENGTH': lane_path_length,
  }
  radar_lead2_values = {
    'SET_ME_X88': 0x88,
    'SET_ME_X78': 0x78,
    'LEAD_DISTANCE_MAYBE': 0,
  }
  return [packer.make_can_msg("RADAR_LEAD", bus, radar_lead_values),
          packer.make_can_msg("RADAR_LEAD2", bus, radar_lead2_values)]


def create_lane_path(packer, bus, mux, offsets):
  # one frame of the lane the dash draws, with the four offsets the multiplexer value stands for
  first = ((mux - 1) % 16) * 4
  values = {'MUX': mux}
  values.update({f'PATH_OFFSET_{i + 1}': offsets[first + i] for i in range(4)})
  return packer.make_can_msg("LANE_PATH", bus, values)


def create_hud_object(packer, bus, mux, hud_object=None):
  # one slot of the cars the dash draws; without an object, the values the radar sends for an empty slot
  values = {
    'MUX': mux,
    'OBJECT_ID': 0,
    'IS_LEAD_CAR': 0,
    'CAR_TYPE': -1,
    'ROTATION': -128,
    'LONG_DIST': 196.9,
    'LAT_DIST': 204.7,
  }
  if hud_object is not None:
    values.update(hud_object)
  return packer.make_can_msg("HUD_OBJECTS", bus, values)


def spam_buttons_command(packer, CAN, button_val, CP, ambient_light=None):
  values = {
    'CRUISE_BUTTONS': button_val,
    'CRUISE_SETTING': 0,
  }
  if ambient_light is not None:
    # CAN FD: the car's own frames carry this sensor value, so a frame sent among them repeats it
    values['AMBIENT_LIGHT_MAYBE'] = ambient_light
  # send buttons to camera on radarless (camera does ACC) cars
  bus = CAN.camera if CP.flags & HondaFlags.BOSCH_RADARLESS else CAN.pt
  return packer.make_can_msg("SCM_BUTTONS", bus, values)


def create_camera_buttons(packer, CAN, cruise_buttons, cruise_setting, ambient_light, ones_boh):
  # CAN FD: openpilot's copy of the car's SCM_BUTTONS for the camera. It repeats everything the car sends
  values = {
    'CRUISE_BUTTONS': cruise_buttons,
    'CRUISE_SETTING': cruise_setting,
    'AMBIENT_LIGHT_MAYBE': ambient_light,
    'ONES_BOH': ones_boh,
  }
  return packer.make_can_msg("SCM_BUTTONS", CAN.camera, values)


def honda_checksum(address: int, sig, d: bytearray) -> int:
  s = 0
  extended = address > 0x7FF
  addr = address
  while addr:
    s += addr & 0xF
    addr >>= 4
  for i in range(len(d)):
    x = d[i]
    if i == len(d) - 1:
      x >>= 4
    s += (x & 0xF) + (x >> 4)
  s = 8 - s
  if extended:
    # Every 29-bit address of the 2026 Pilot is above 0x6000000, and its checksum comes out right with 10. The 3 comes
    # from the two addresses known before, 0x33DA and 0x33DB. It isn't known where between them the rule changes
    s += 10 if address > 0x100000 else 3
  return s & 0xF
