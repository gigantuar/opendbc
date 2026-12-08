import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, CanData, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.car_helpers import interfaces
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
