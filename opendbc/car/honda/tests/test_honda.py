import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, CanData, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.camera_buttons import LKAS_PRESS_COPIES, LKAS_PRESS_RETRY_FRAMES
from opendbc.car.honda.carcontroller import HUD_STATE_CHANGE_FRAMES
from opendbc.car.honda.carstate import SCM_BUTTONS_FRESH_FRAMES
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.values import CAR, DBC, CruiseButtons, CruiseSettings, HondaFlags
from opendbc.safety.tests.libsafety import libsafety_py


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"


class HondaCarTest(unittest.TestCase):
  """The car's frames go into the car code, one 100 Hz step at a time, and the frames it sends come back decoded"""
  CAR = CAR.HONDA_PILOT_4G_MMR
  ALPHA_LONG = False
  PT_ADDRS: tuple[int, ...] = ()  # of the car's messages that decide how it is set up

  def setUp(self):
    self._setup(self.CAR)

  def _setup(self, car):
    CarInterface = interfaces[car]
    fingerprint = gen_empty_fingerprint()
    fingerprint[0].update(dict.fromkeys(self.PT_ADDRS, 8))
    self.CP = CarInterface.get_params(car, fingerprint, [], alpha_long=self.ALPHA_LONG, is_release=False, docs=False)
    self.CP_SP = CarInterface.get_params_sp(self.CP, car, fingerprint, [], alpha_long=self.ALPHA_LONG, is_release_sp=False, docs=False)
    self.CI = CarInterface(self.CP, self.CP_SP)
    self.CAN = CanBus(self.CP)
    self.car_packer = CANPacker(DBC[car][Bus.pt])  # the car's own frames, with their own counters
    self.sent_parsers = {}
    self.frame = 0
    self.model = None  # openpilot's driving model output, for what the car code draws on the dash from it
    self.steer_status = {"STEER_STATUS": 0, "STEER_CONTROL_ACTIVE": 1}

  def _car_frames(self):
    return [self.car_packer.make_can_msg("STEER_STATUS", self.CAN.pt, self.steer_status)]

  def _car_frames_read(self):
    """What openpilot does between reading the car's frames and the controls step"""

  def _decode(self, name, bus, addr, dat, nanos):
    parser = self.sent_parsers.setdefault((name, bus), CANParser(DBC[self.CAR][Bus.pt], [(name, 0)], bus))
    self.assertEqual({addr}, parser.update([(nanos, [CanData(addr, dat, bus)])]))  # it parsed, so counter and checksum are right
    return dict(parser.vl[name])

  def _step(self, CC=None, CC_SP=None):
    CC = structs.CarControl() if CC is None else CC
    CC_SP = structs.CarControlSP() if CC_SP is None else CC_SP
    nanos = int((self.frame + 1) * DT_CTRL * 1e9)
    self.CI.update([(nanos, [CanData(addr, dat, bus) for addr, dat, bus in self._car_frames()])])
    self._car_frames_read()
    _, sendcan = self.CI.apply(CC.as_reader(), CC_SP, nanos, self.model)
    self.frame += 1
    return nanos, sendcan

  def _sent(self, name, bus, frames, CC=None, CC_SP=None):
    out = []
    for _ in range(frames):
      nanos, sendcan = self._step(CC, CC_SP)
      addr = self.car_packer.dbc.name_to_msg[name].address
      out += [self._decode(name, bus, addr, dat, nanos) for a, dat, b in sendcan if a == addr and b == bus]
    return out


class TestHondaCanfdDash(HondaCarTest):
  """The lane-keeping status openpilot shows on a CAN FD Honda's dash (LKAS_HUD)"""

  @staticmethod
  def _mads(enabled):
    return structs.CarControlSP(mads=structs.ModularAssistiveDrivingSystem(available=True, enabled=enabled))

  def _hud(self, frames, CC=None, CC_SP=None):
    return self._sent("LKAS_HUD", self.CAN.lkas, frames, CC, CC_SP)

  def test_dashed_while_on_solid_while_steering(self):
    steering = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=0.3))
    for CC, CC_SP, dashed, solid in [
      (None, self._mads(False), 0, 0),      # lane keeping off
      (None, self._mads(True), 1, 0),       # on, not steering
      (steering, self._mads(True), 1, 1),   # steering
      (None, self._mads(True), 1, 0),
      (None, self._mads(False), 0, 0),
    ]:
      hud = self._hud(50, CC, CC_SP)
      self.assertEqual(5, len(hud))
      for msg in hud:
        self.assertEqual((dashed, solid), (msg["DASHED_LANES"], msg["SOLID_LANES"]))
        self.assertEqual((1, 3, 0), (msg["LKAS_READY"], msg["LANE_LINES"], msg["LKAS_PROBLEM"]))

  def test_dashed_without_mads(self):
    # without MADS, lane keeping is on whenever openpilot shows its lanes
    for visible in (False, True, False):
      CC = structs.CarControl(hudControl=structs.CarControl.HUDControl(lanesVisible=visible))
      self.assertEqual([int(visible)] * 3, [msg["DASHED_LANES"] for msg in self._hud(30, CC)])

  def test_not_solid_at_the_steering_limit(self):
    steering = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=1.0))
    solid = [msg["SOLID_LANES"] for msg in self._hud(600, steering, self._mads(True))]
    self.assertEqual(1, solid[0])   # the command ramps up to the limit
    self.assertEqual(0, solid[-1])  # at the limit
    self.assertEqual(sorted(solid, reverse=True), solid)
    easing = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=0.9))
    self.assertEqual(1, self._hud(50, easing, self._mads(True))[-1]["SOLID_LANES"])

  def test_state_change_pulse(self):
    # 3 s at the start and after each change of whether the dash shows steering, and not in between
    pulse = [1] * HUD_STATE_CHANGE_FRAMES
    steering = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=0.3))
    for CC in (None, steering, None):
      changes = [msg["LKAS_STATE_CHANGE"] for msg in self._hud(1000, CC, self._mads(True))]
      self.assertEqual(pulse + [0] * (100 - HUD_STATE_CHANGE_FRAMES), changes)
    # a second change during a pulse starts the 3 s again
    changes = [msg["LKAS_STATE_CHANGE"] for msg in self._hud(100, steering, self._mads(True)) + self._hud(1000, None, self._mads(True))]
    self.assertEqual([1] * 10 + pulse + [0] * (100 - HUD_STATE_CHANGE_FRAMES), changes)

  def test_problem_on_permanent_steering_fault(self):
    self.assertEqual(0, self._hud(20)[-1]["LKAS_PROBLEM"])
    self.steer_status["STEER_STATUS"] = 5  # fault_1
    self.assertEqual(1, self._hud(20)[-1]["LKAS_PROBLEM"])
    self.steer_status["STEER_STATUS"] = 6  # tmp_fault: not permanent
    self.assertEqual(0, self._hud(20)[-1]["LKAS_PROBLEM"])

  def test_other_hondas_unchanged(self):
    # a radarless Honda: the state-change flag held, dashed and solid both follow active steering
    self._setup(CAR.HONDA_CIVIC_2022)
    steering = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=1.0))
    for CC, active in ((None, 0), (steering, 1)):
      for msg in self._sent("LKAS_HUD", self.CAN.lkas, 600, CC, self._mads(True)):
        self.assertEqual((1, active, active), (msg["LKAS_STATE_CHANGE"], msg["DASHED_LANES"], msg["SOLID_LANES"]))


class TestHondaCanfdSteering(HondaCarTest):
  def _torque(self, frames, CC):
    return [msg["STEER_TORQUE"] for msg in self._sent("STEERING_CONTROL", self.CAN.pt, frames, CC)]

  def test_restarts_from_zero_when_not_accepted(self):
    # while the power steering isn't accepting commands, each command is one rate-limit step from zero. Once it accepts
    # them, the command ramps up from there
    steering = structs.CarControl(latActive=True, actuators=structs.CarControl.Actuators(torque=-1.0))
    self._step()  # the power steering's status has arrived
    ramp = self._torque(20, steering)
    self.assertEqual(sorted(set(ramp)), ramp)
    self.assertGreater(ramp[-1], 10 * ramp[0])

    self.steer_status["STEER_CONTROL_ACTIVE"] = 0
    self._torque(1, steering)  # this command still continues the ramp, and the next ones don't
    self.assertEqual([ramp[0]] * 50, self._torque(50, steering))

    self.steer_status["STEER_CONTROL_ACTIVE"] = 1
    self.assertEqual(ramp, self._torque(20, steering))


class TestHondaCanfdCameraButtons(HondaCarTest):
  """
  On CAN FD, openpilot sends the camera a copy of the car's SCM_BUTTONS with an LKAS press left out, engaged or not.
  The car code runs against the panda's real safety code: the car's frames go to both, and every copy must pass the panda
  """

  def _setup(self, car):
    super()._setup(car)
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(self.CP_SP.safetyParam)
    cfg = self.CP.safetyConfigs[-1]
    self.assertEqual(0, self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam))
    self.safety.init_tests()
    self.driver = {"CRUISE_BUTTONS": 0, "CRUISE_SETTING": 0, "AMBIENT_LIGHT_MAYBE": 130, "ONES_BOH": 1}
    self.lkas_ready = 0
    self.car_sends_buttons = True

  def _car_frames(self):
    frames = super()._car_frames()
    if self.car_sends_buttons and self.frame % 4 == 2:  # 25 Hz
      buttons = self.car_packer.make_can_msg("SCM_BUTTONS", self.CAN.pt, self.driver)
      self.assertTrue(self.safety.safety_rx_hook(libsafety_py.make_CANPacket(buttons[0], self.CAN.pt, buttons[1])))
      frames += [buttons, self.car_packer.make_can_msg("LKAS_HUD", self.CAN.camera, {"LKAS_READY": self.lkas_ready})]
    return frames

  def _copies(self, frames, CC=None, CC_SP=None):
    copies = []
    for _ in range(frames):
      nanos, sendcan = self._step(CC, CC_SP)
      for addr, dat, bus in sendcan:
        if addr == 0x296 and bus == self.CAN.camera:
          self.assertTrue(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)), (self.frame, dat.hex()))
          copies.append(dict(self._decode("SCM_BUTTONS", bus, addr, dat, nanos), frame=self.frame - 1, counter=(dat[3] >> 4) & 0x3))
    return copies

  def _assert_copy(self, copy):
    expected = dict(self.driver)
    if expected["CRUISE_SETTING"] == CruiseSettings.LKAS:
      expected["CRUISE_SETTING"] = 0
    self.assertEqual(expected, {k: copy[k] for k in expected})

  def test_no_copy_before_car_frame(self):
    # nothing to copy until the car's SCM_BUTTONS has arrived (the panda would refuse it too)
    self.car_sends_buttons = False
    self.assertEqual([], self._copies(40))
    # the car's first frame at frame 42, the first copy at the next 25 Hz slot (44)
    self.car_sends_buttons = True
    self.assertEqual(list(range(44, 140, 4)), [c["frame"] for c in self._copies(100)])

  def test_copy_not_engaged(self):
    # whatever the driver does, the camera gets it at 25 Hz, minus an LKAS press, and the car's own frames stay blocked
    states = [
      {},
      {"CRUISE_SETTING": CruiseSettings.LKAS},
      {"CRUISE_SETTING": 0},
      {"CRUISE_BUTTONS": CruiseButtons.MAIN},
      {"CRUISE_BUTTONS": 0, "CRUISE_SETTING": CruiseSettings.DISTANCE},
      {"CRUISE_BUTTONS": CruiseButtons.DECEL_SET, "CRUISE_SETTING": 0},
      {"CRUISE_BUTTONS": CruiseButtons.RES_ACCEL, "AMBIENT_LIGHT_MAYBE": 3},
      {"CRUISE_BUTTONS": CruiseButtons.CANCEL, "ONES_BOH": 0},
      {"CRUISE_BUTTONS": 0, "CRUISE_SETTING": CruiseSettings.LKAS, "ONES_BOH": 1},
      {"CRUISE_SETTING": 0},
    ]
    self._copies(8)
    for change in states:
      self.driver.update(change)
      self._copies(8)  # the copy follows the car's frame
      for _ in range(3):
        copies = self._copies(4)
        self.assertEqual(1, len(copies))
        self._assert_copy(copies[0])
        self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
        self.assertFalse(self.safety.get_controls_allowed())

  def test_copy_stops_when_car_frames_stop(self):
    # If the car's SCM_BUTTONS stop (a module dropping off the bus), the copy stops within 0.2 s instead of repeating
    # the last frame, here one with a button held. It starts again with the car's next frame, and the panda takes it.
    self.driver["CRUISE_BUTTONS"] = CruiseButtons.RES_ACCEL
    self.assertGreater(len(self._copies(80)), 0)
    last_car_frame = 78  # the car sends at frame % 4 == 2
    self.car_sends_buttons = False
    copies = self._copies(100)
    for copy in copies:
      self._assert_copy(copy)  # the last frame the car sent
    sent = [c["frame"] for c in copies]
    self.assertTrue(sent)
    self.assertLessEqual(max(sent) - last_car_frame, SCM_BUTTONS_FRESH_FRAMES)
    self.assertEqual(sent, list(range(sent[0], sent[-1] + 1, 4)))  # at 25 Hz until then, and nothing after

    self.driver["CRUISE_BUTTONS"] = 0  # released while the frames were missing
    self.car_sends_buttons = True
    first_car_frame = next(f for f in range(self.frame, self.frame + 4) if f % 4 == 2)
    resumed = self._copies(16)
    for copy in resumed:
      self._assert_copy(copy)  # the current frame, not the held button
    self.assertEqual(3, len(resumed))
    self.assertLessEqual(resumed[0]["frame"] - first_car_frame, 4)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))  # the car's frames are blocked from the camera again

  def test_copy_counter_own(self):
    # openpilot's cancel and resume frames to the car don't pause the copy, and don't touch its counter
    self._copies(8)
    cancel = structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True))
    resume = structs.CarControl(enabled=True, cruiseControl=structs.CarControl.CruiseControl(resume=True))
    copies = []
    for i in range(80):
      if i < 40:
        # not engaged: a short cancel, as when openpilot disengages with cruise still on
        copies += self._copies(1, cancel if i % 10 in (1, 2) else None)
      else:
        # engaged: a short resume from standstill
        self.safety.set_controls_allowed(True)
        copies += self._copies(1, resume if i % 10 in (5, 6, 7) else structs.CarControl(enabled=True))
    self.assertEqual(20, len(copies))
    counters = [c["counter"] for c in copies]
    self.assertEqual([(counters[0] + n) % 4 for n in range(20)], counters)
    for copy in copies:
      self._assert_copy(copy)

  def test_lkas_presses(self):
    # engaged with the camera's lane keeping on, openpilot sends three LKAS presses and then the driver's frames again.
    # While lane keeping stays on, it tries again 500 frames after the last press. The first try comes no sooner than
    # 500 frames after start-up
    self.lkas_ready = 1
    CC = structs.CarControl(enabled=True)
    self.safety.set_controls_allowed(True)
    self.assertEqual([0] * 124, [c["CRUISE_SETTING"] for c in self._copies(LKAS_PRESS_RETRY_FRAMES, CC)])  # frames 4-496
    presses = [CruiseSettings.LKAS] * LKAS_PRESS_COPIES
    self.assertEqual(presses + [0] * 7, [c["CRUISE_SETTING"] for c in self._copies(40, CC)])  # presses at frames 500, 504, 508
    self.assertEqual([0] * 117, [c["CRUISE_SETTING"] for c in self._copies(468, CC)])  # frames 540-1004
    self.assertEqual(presses, [c["CRUISE_SETTING"] for c in self._copies(12, CC)])  # 1008, 1012, 1016

    # once the camera's lane keeping is off, no more presses, and the driver's LKAS press is still left out
    self.lkas_ready = 0
    self.driver["CRUISE_SETTING"] = CruiseSettings.LKAS
    self.assertEqual([0] * 150, [c["CRUISE_SETTING"] for c in self._copies(600, CC)])

  def test_lkas_presses_only_engaged(self):
    # while not engaged, the camera's lane keeping being on changes nothing, because the panda would refuse the press
    self.lkas_ready = 1
    self.assertEqual([0] * 249, [c["CRUISE_SETTING"] for c in self._copies(1000)])
    # nor while openpilot sends a cancel or a resume
    self.safety.set_controls_allowed(True)
    for cruise in (structs.CarControl.CruiseControl(cancel=True), structs.CarControl.CruiseControl(resume=True)):
      self.assertEqual([0] * 25, [c["CRUISE_SETTING"] for c in self._copies(100, structs.CarControl(enabled=True, cruiseControl=cruise))])

  def test_lkas_press_cut_short(self):
    # a press cut short by a disengagement is dropped. It isn't finished at the next engagement without a new check of
    # the camera's lane keeping
    self.lkas_ready = 1
    self._copies(LKAS_PRESS_RETRY_FRAMES)
    CC = structs.CarControl(enabled=True)
    self.safety.set_controls_allowed(True)
    self.assertEqual([CruiseSettings.LKAS], [c["CRUISE_SETTING"] for c in self._copies(4, CC)])
    self.safety.set_controls_allowed(False)
    self.assertEqual([0, 0], [c["CRUISE_SETTING"] for c in self._copies(8)])
    self.lkas_ready = 0
    self._copies(8)
    self.safety.set_controls_allowed(True)
    self.assertEqual([0] * 25, [c["CRUISE_SETTING"] for c in self._copies(100, CC)])

  def test_frames_to_the_car_repeat_the_sensor_value(self):
    # openpilot's own cancel, resume and speed-change presses go to the car's side, among the car's frames
    self._copies(8)
    icbm = structs.IntelligentCruiseButtonManagement(sendButton=structs.IntelligentCruiseButtonManagement.SendButtonState.increase)
    for CC, CC_SP, button in [
      (structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True)), None, CruiseButtons.CANCEL),
      (structs.CarControl(enabled=True, cruiseControl=structs.CarControl.CruiseControl(resume=True)), None, CruiseButtons.RES_ACCEL),
      (structs.CarControl(enabled=True), structs.CarControlSP(intelligentCruiseButtonManagement=icbm), CruiseButtons.RES_ACCEL),
    ]:
      sent = self._sent("SCM_BUTTONS", self.CAN.pt, 20, CC, CC_SP)
      self.assertTrue(sent)
      for msg in sent:
        self.assertEqual((button, 0, 130, 0), (msg["CRUISE_BUTTONS"], msg["CRUISE_SETTING"], msg["AMBIENT_LIGHT_MAYBE"], msg["ONES_BOH"]))

  def test_other_hondas_unchanged(self):
    # a radarless Honda: no copies, and the frames openpilot sends in the car's place (to the camera there) carry nothing extra
    self._setup(CAR.HONDA_CIVIC_2022)
    self.driver.pop("ONES_BOH")
    self.safety.set_controls_allowed(True)
    self.assertEqual([], self._sent("SCM_BUTTONS", self.CAN.camera, 600, structs.CarControl(enabled=True)))
    resume = structs.CarControl(enabled=True, cruiseControl=structs.CarControl.CruiseControl(resume=True))
    sent = self._sent("SCM_BUTTONS", self.CAN.camera, 20, resume)
    self.assertEqual(20, len(sent))
    for msg in sent:
      self.assertEqual((CruiseButtons.RES_ACCEL, 0, 0), (msg["CRUISE_BUTTONS"], msg["CRUISE_SETTING"], msg["AMBIENT_LIGHT_MAYBE"]))


if __name__ == "__main__":
  unittest.main()
