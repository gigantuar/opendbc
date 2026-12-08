import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, CanData, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.carcontroller import HUD_STATE_CHANGE_FRAMES
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.values import CAR, DBC, HondaFlags


class TestHondaFingerprint(unittest.TestCase):
  def test_tja_bosch_only(self):
    for car_model in CAR:
      if car_model.config.flags & HondaFlags.BOSCH_TJA_CONTROL:
        assert car_model.config.flags & HondaFlags.BOSCH, "Nidec car found with TJA control"


class HondaCarTest(unittest.TestCase):
  """The car's frames go into the car code, one 100 Hz step at a time, and the frames it sends come back decoded"""
  CAR = CAR.HONDA_PILOT_4G_MMR

  def setUp(self):
    self._setup(self.CAR)

  def _setup(self, car):
    CarInterface = interfaces[car]
    fingerprint = gen_empty_fingerprint()
    self.CP = CarInterface.get_params(car, fingerprint, [], alpha_long=False, is_release=False, docs=False)
    self.CP_SP = CarInterface.get_params_sp(self.CP, car, fingerprint, [], alpha_long=False, is_release_sp=False, docs=False)
    self.CI = CarInterface(self.CP, self.CP_SP)
    self.CAN = CanBus(self.CP)
    self.car_packer = CANPacker(DBC[car][Bus.pt])  # the car's own frames, with their own counters
    self.sent_parsers = {}
    self.frame = 0
    self.steer_status = {"STEER_STATUS": 0, "STEER_CONTROL_ACTIVE": 1}

  def _car_frames(self):
    return [self.car_packer.make_can_msg("STEER_STATUS", self.CAN.pt, self.steer_status)]

  def _decode(self, name, bus, addr, dat, nanos):
    parser = self.sent_parsers.setdefault((name, bus), CANParser(DBC[self.CAR][Bus.pt], [(name, 0)], bus))
    self.assertEqual({addr}, parser.update([(nanos, [CanData(addr, dat, bus)])]))  # it parsed, so counter and checksum are right
    return dict(parser.vl[name])

  def _step(self, CC=None, CC_SP=None):
    CC = structs.CarControl() if CC is None else CC
    CC_SP = structs.CarControlSP() if CC_SP is None else CC_SP
    nanos = int((self.frame + 1) * DT_CTRL * 1e9)
    self.CI.update([(nanos, [CanData(addr, dat, bus) for addr, dat, bus in self._car_frames()])])
    _, sendcan = self.CI.apply(CC.as_reader(), CC_SP, nanos)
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


if __name__ == "__main__":
  unittest.main()
