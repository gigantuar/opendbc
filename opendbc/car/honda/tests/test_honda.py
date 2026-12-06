import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, CanData, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.carstate import SCM_BUTTONS_FRESH_FRAMES
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.values import CAR, DBC, CruiseButtons, CruiseSettings, HondaFlags
from opendbc.safety.tests.libsafety import libsafety_py


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"


class TestHondaLkasFilter(unittest.TestCase):
  """
  The LKAS filter: on CAN FD, OP sends the camera a copy of the driver's SCM_BUTTONS with any LKAS press left out,
  engaged or not, so the camera never sees the LKAS button. The car code runs against the panda's real safety code: the
  car's frames go to both, and every frame OP sends the camera must pass the panda
  """

  def _setup(self, car):
    CarInterface = interfaces[car]
    fingerprint = gen_empty_fingerprint()
    CP = CarInterface.get_params(car, fingerprint, [], alpha_long=False, is_release=False, docs=False)
    CP_SP = CarInterface.get_params_sp(CP, car, fingerprint, [], alpha_long=False, is_release_sp=False, docs=False)
    self.CI = CarInterface(CP, CP_SP)
    self.CAN = CanBus(CP)
    self.car_packer = CANPacker(DBC[car][Bus.pt])  # the car's own frames, with their own counters
    self.parser = CANParser(DBC[car][Bus.pt], [("SCM_BUTTONS", 0)], self.CAN.camera)

    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(CP_SP.safetyParam)
    cfg = CP.safetyConfigs[-1]
    self.assertEqual(0, self.safety.set_safety_hooks(cfg.safetyModel.raw, cfg.safetyParam))
    self.safety.init_tests()
    self.frame = 0
    self.driver = {"CRUISE_BUTTONS": 0, "CRUISE_SETTING": 0, "AMBIENT_LIGHT_MAYBE": 130, "ONES_BOH": 1}
    self.lkas_ready = 0

  def setUp(self):
    self._setup(CAR.HONDA_PILOT_4G_MMR)

  def _step(self, CC=None, car_frames=True):
    # one 100 Hz control frame. The car sends SCM_BUTTONS at 25 Hz; OP's copies to the camera are returned, decoded
    if CC is None:
      CC = structs.CarControl()
    nanos = int((self.frame + 1) * DT_CTRL * 1e9)
    frames = []
    if car_frames and self.frame % 4 == 2:
      frames.append(self.car_packer.make_can_msg("SCM_BUTTONS", self.CAN.pt, self.driver))
      frames.append(self.car_packer.make_can_msg("LKAS_HUD", self.CAN.camera, {"LKAS_READY": self.lkas_ready}))
    for addr, dat, bus in frames:
      self.assertTrue(self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus % 4, dat)) or bus != self.CAN.pt)
    self.CI.update([(nanos, [CanData(addr, dat, bus) for addr, dat, bus in frames])])
    _, sendcan = self.CI.apply(CC.as_reader(), structs.CarControlSP(), nanos)
    self.frame += 1

    copies = []
    for addr, dat, bus in sendcan:
      if addr == 0x296 and bus == self.CAN.camera:
        self.assertTrue(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus % 4, dat)), (self.frame, dat.hex()))
        self.assertEqual({addr}, self.parser.update([(nanos, [CanData(addr, dat, bus)])]))  # parsed: counter, checksum ok
        copies.append(dict(self.parser.vl["SCM_BUTTONS"], counter=(dat[3] >> 4) & 0x3))
    return copies

  def _run(self, frames, CC=None):
    copies = []
    for _ in range(frames):
      copies += self._step(CC)
    return copies

  def _assert_copy(self, copy, lkas_left_out=True):
    expected = dict(self.driver)
    if lkas_left_out and expected["CRUISE_SETTING"] == CruiseSettings.LKAS:
      expected["CRUISE_SETTING"] = 0
    self.assertEqual(expected, {k: copy[k] for k in expected})

  def test_no_copy_before_car_frame(self):
    # nothing to copy until the car's SCM_BUTTONS has arrived (the panda would refuse it too)
    for _ in range(40):
      self.assertEqual([], self._step(car_frames=False))
    # the car's first frame at frame 42, OP's first copy at the next 25 Hz slot (44)
    self.assertEqual(24, len(self._run(100)))

  def test_copy_not_engaged(self):
    # whatever the driver does, the camera gets it at 25 Hz, minus an LKAS press, and the stock frames stay blocked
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
    self._run(8)
    for change in states:
      self.driver.update(change)
      self._run(8)  # OP's copy follows the car's frame
      for _ in range(3):
        copies = self._run(4)
        self.assertEqual(1, len(copies))
        self._assert_copy(copies[0])
        self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
        self.assertFalse(self.safety.get_controls_allowed())

  def test_copy_stops_when_car_frames_stop(self):
    # If the car's SCM_BUTTONS stop (a module dropping off the bus), the copy stops within 0.2 s instead of repeating
    # the last frame, here one with a button held. It starts again with the car's next frame, and the panda takes it.
    self.driver["CRUISE_BUTTONS"] = CruiseButtons.RES_ACCEL
    self.assertGreater(len(self._run(80)), 0)
    last_car_frame = 78  # the car sends at frame % 4 == 2
    sent = []
    for _ in range(100):
      frame = self.frame
      for copy in self._step(car_frames=False):
        sent.append(frame)
        self._assert_copy(copy)  # the last frame the car sent
    self.assertTrue(sent)
    self.assertLessEqual(max(sent) - last_car_frame, SCM_BUTTONS_FRESH_FRAMES)
    self.assertEqual(sent, list(range(sent[0], sent[-1] + 1, 4)))  # at 25 Hz until then, and nothing after

    self.driver["CRUISE_BUTTONS"] = 0  # released while the frames were missing
    first_car_frame = next(f for f in range(self.frame, self.frame + 4) if f % 4 == 2)
    resumed = []
    for _ in range(16):
      frame = self.frame
      for copy in self._step():
        resumed.append(frame)
        self._assert_copy(copy)  # the current frame, not the held button
    self.assertEqual(3, len(resumed))
    self.assertLessEqual(resumed[0] - first_car_frame, 4)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))  # the car's frames are blocked from the camera again

  def test_copy_counter_own(self):
    # openpilot's cancel and resume frames to the car don't pause the copy, and don't touch its counter
    self._run(8)
    cancel = structs.CarControl(cruiseControl=structs.CarControl.CruiseControl(cancel=True))
    resume = structs.CarControl(enabled=True, cruiseControl=structs.CarControl.CruiseControl(resume=True))
    copies = []
    for i in range(80):
      if i < 40:
        # not engaged: a short cancel, as when openpilot disengages with cruise still on
        self.safety.set_cruise_engaged_prev(True)
        copies += self._step(cancel if i % 10 in (1, 2) else None)
      else:
        # engaged: a short resume from standstill
        self.safety.set_controls_allowed(True)
        copies += self._step(resume if i % 10 in (5, 6, 7) else structs.CarControl(enabled=True))
    self.assertEqual(20, len(copies))
    counters = [c["counter"] for c in copies]
    self.assertEqual([(counters[0] + n) % 4 for n in range(20)], counters)
    for copy in copies:
      self._assert_copy(copy)

  def test_recovery_presses(self):
    # engaged with stock LKAS on: three LKAS presses, then the driver's frames again; retried 500 frames after the last
    # press while stock LKAS stays on. As with the existing takeover, the first press waits until 500 frames after the controller starts
    self.lkas_ready = 1
    self._run(500)
    CC = structs.CarControl(enabled=True)
    self.safety.set_controls_allowed(True)
    self.assertEqual(500, self.frame)
    settings = [c["CRUISE_SETTING"] for c in self._run(40, CC)]
    self.assertEqual([CruiseSettings.LKAS] * 3 + [0] * 7, settings)  # presses at frames 500, 504, 508
    self.assertEqual([0] * 117, [c["CRUISE_SETTING"] for c in self._run(468, CC)])  # frames 540-1004
    self.assertEqual([CruiseSettings.LKAS] * 3, [c["CRUISE_SETTING"] for c in self._run(12, CC)])  # 1008, 1012, 1016

    # once stock LKAS is off, no more presses, and the driver's LKAS press is still left out
    self.lkas_ready = 0
    self.driver["CRUISE_SETTING"] = CruiseSettings.LKAS
    self.assertEqual([0] * 150, [c["CRUISE_SETTING"] for c in self._run(600, CC)])

  def test_recovery_press_cut_short(self):
    # a recovery press cut short by a disengagement is dropped: it isn't finished at the next engagement unchecked
    self.lkas_ready = 1
    self._run(500)
    CC = structs.CarControl(enabled=True)
    self.safety.set_controls_allowed(True)
    while not self._step(CC):
      pass
    self.safety.set_controls_allowed(False)
    copies = self._run(8)
    self.assertEqual([0, 0], [c["CRUISE_SETTING"] for c in copies])
    self.lkas_ready = 0
    self._run(8)
    self.safety.set_controls_allowed(True)
    self.assertEqual([0] * 25, [c["CRUISE_SETTING"] for c in self._run(100, CC)])

  def test_radarless_unchanged(self):
    # radarless Hondas keep the engaged-only takeover: no copy while not engaged
    self._setup(CAR.HONDA_CIVIC_2022)
    self.driver.pop("ONES_BOH")
    self.assertEqual([], self._run(100))
    self.safety.set_controls_allowed(True)
    self.assertEqual(25, len(self._run(100, structs.CarControl(enabled=True))))


if __name__ == "__main__":
  unittest.main()
