"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import unittest

from opendbc.testing import parameterized

from opendbc.can import CANPacker
from opendbc.car import Bus, CanData, gen_empty_fingerprint
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.structs import CarParams
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda.hondacan import CanBus
from opendbc.car.honda.values import CAR, DBC
from opendbc.sunnypilot.car.honda.carstate_ext import speed_limit_from_sign
from opendbc.sunnypilot.car.honda.eps_mod import EpsModCarController
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP

CarFw = CarParams.CarFw


class TestHondaEpsMod(unittest.TestCase):

  @parameterized("car_name, fw", [(CAR.HONDA_CIVIC, b'39990-TBA,A030\x00\x00'), (CAR.HONDA_CIVIC, b'39990-TBA-A030\x00\x00'),
                                  (CAR.HONDA_CLARITY, b'39990-TRW-A020\x00\x00'), (CAR.HONDA_CLARITY, b'39990,TRW,A020\x00\x00')])
  def test_eps_mod_fingerprint(self, car_name, fw):
    fingerprint = gen_empty_fingerprint()
    car_fw = [CarFw(ecu="eps", fwVersion=fw)]

    CarInterface = interfaces[car_name]
    CP = CarInterface.get_params(car_name, fingerprint, car_fw, False, False, False)
    _ = CarInterface.get_params_sp(CP, car_name, fingerprint, car_fw, False, False, False)

    self.assertFalse(CP.dashcamOnly)

  @parameterized("fw, expected", [(b'39990-TBA,A030\x00\x00', [3840, 2560, -2898, -3840]),  # modified: nonlinear lookup
                                  (b'39990-TBA-A030\x00\x00', None)])  # stock: no lookup, upstream STEER_MAX applies
  def test_eps_mod_apply_torque(self, fw, expected):
    car_name = CAR.HONDA_CIVIC
    fingerprint = gen_empty_fingerprint()
    car_fw = [CarFw(ecu="eps", fwVersion=fw)]

    CarInterface = interfaces[car_name]
    CP = CarInterface.get_params(car_name, fingerprint, car_fw, False, False, False)
    CP.carFw = car_fw
    CP_SP = CarInterface.get_params_sp(CP, car_name, fingerprint, car_fw, False, False, False)

    CC = EpsModCarController(CP, CP_SP)
    if expected is None:
      self.assertIsNone(CC.eps_mod_lookup)
      return
    for limited_torque, exp in zip([-1.0, -0.32, 0.5, 1.2], expected, strict=True):
      self.assertEqual(CC.get_apply_torque(limited_torque), exp)


class TestHondaSignSpeedLimit(unittest.TestCase):
  MPH = CV.MPH_TO_MS
  KPH = CV.KPH_TO_MS

  @parameterized("sign, is_metric, expected", [
    (0x61, False, 5 * MPH),    # US-style sign, 1 step of 5
    (0x66, False, 30 * MPH),
    (0x78, False, 120 * MPH),  # the highest US-style step
    (0x79, False, 0.0),        # past it
    (0x7D, False, 0.0),        # "no limit read"
    (0xC8, False, 40 * MPH),   # North American sign
    (0x05, True, 50 * KPH),    # other signs count in steps of 10
    (0x10, True, 160 * KPH),
    (0x11, True, 0.0),
    (0x66, True, 30 * KPH),    # the unit is the dash's
    (0x25, False, 0.0),        # sign type "no sign"
    (0x60, False, 0.0),        # no steps
    (0x00, False, 0.0),
  ])
  def test_speed_limit_from_sign(self, sign, is_metric, expected):
    self.assertAlmostEqual(expected, speed_limit_from_sign(sign, is_metric))

  @parameterized("car_name, has_message, expected", [(CAR.HONDA_PILOT_4G_MMR, True, True), (CAR.HONDA_PILOT_4G_MMR, False, False),
                                                    (CAR.HONDA_CIVIC_2022, True, False)])
  def test_read_only_where_the_camera_sends_it(self, car_name, has_message, expected):
    fingerprint = gen_empty_fingerprint()
    CarInterface = interfaces[car_name]
    CP = CarInterface.get_params(car_name, fingerprint, [], False, False, False)
    if has_message:
      fingerprint[CanBus(CP).camera][0x35E] = 8
    CP_SP = CarInterface.get_params_sp(CP, car_name, fingerprint, [], False, False, False)
    self.assertEqual(expected, bool(CP_SP.flags & HondaFlagsSP.HAS_CAMERA_MESSAGES))

  def test_car_state(self):
    car_name = CAR.HONDA_PILOT_4G_MMR
    fingerprint = gen_empty_fingerprint()
    CarInterface = interfaces[car_name]
    CP = CarInterface.get_params(car_name, fingerprint, [], False, False, False)
    fingerprint[CanBus(CP).camera][0x35E] = 8
    CP_SP = CarInterface.get_params_sp(CP, car_name, fingerprint, [], False, False, False)
    CI = CarInterface(CP, CP_SP)
    packer = CANPacker(DBC[car_name][Bus.pt])
    CI.update([(0, [])])  # the first update only tells the parsers which messages are read
    for i, (sign, imperial, expected) in enumerate([(0x69, 1, 45 * self.MPH), (0x7D, 1, 0.0), (0x08, 0, 80 * self.KPH)]):
      frames = [packer.make_can_msg("CAMERA_MESSAGES", CanBus(CP).camera, {"SPEED_LIMIT_SIGN": sign}),
                packer.make_can_msg("CAR_SPEED", CanBus(CP).pt, {"IMPERIAL_UNIT": imperial})]
      _, CS_SP = CI.update([(int((i + 1) * 1e7), [CanData(*f) for f in frames])])
      self.assertAlmostEqual(expected, CS_SP.speedLimit)
