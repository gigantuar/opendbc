import math
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.carlog import carlog
from opendbc.car.car_helpers import interfaces
from opendbc.car.honda import hondacan
from opendbc.car.honda.canfd_long import CAMERA_GONE_FRAMES, EXTENDED_SESSION, GAS_FACTOR, GAS_OFFSET, \
                                         GAS_STEP_MAX, RADAR_ADDR, RADAR_SILENT_FRAMES, RELAY_OPEN_CONTROL_FRAMES, STOP_TRANSMITTING, WIND_FACTOR, \
                                         GasBrake, RadarStandIn, Tick, clear_radar_fault_codes, fault_code_name, log_radar_fault_codes
from opendbc.car.honda.carstate import STARTUP_FAULT_FRAMES
from opendbc.car.honda.dash_lane import DISTANCES, GAIN, HALF_LANE, IDLE_POINTS, MAX_POINTS, NO_POINT, POINTS, SLEW_STEP, DashLane
from opendbc.car.honda.dash_objects import CAR as CAR_OBJECT, LEAD_HOLD_TIME, MAX_OBJECT_ID, CarIdentity, DashObjects, Lead, Smoother, \
                                           lateral_scale, leads_from_model, rotation
from opendbc.car.honda.tests.test_honda import HondaCarTest
from opendbc.car.honda.values import CAR, DBC, HONDA_BOSCH_CANFD, CarControllerParams, HondaSafetyFlags
from opendbc.safety.tests.libsafety import libsafety_py

LongCtrlState = structs.CarControl.Actuators.LongControlState
SafetyModel = structs.CarParams.SafetyModel

TESTER_PRESENT = b"\x02\x3E\x80\x00\x00\x00\x00\x00"
CLEAR_FAULT_CODES = b"\x04\x14\xff\xff\xff\x00\x00\x00"  # every group of codes
READ_FAULT_CODES = b"\x03\x19\x02\x0f\x00\x00\x00\x00"
GO_AHEAD = b"\x30\x00\x0a\x00\x00\x00\x00\x00"         # for the rest of an answer that takes several frames
# what the radar stores while it is silenced: no communication with eight other modules, each pending and confirmed
LOST_COMMUNICATION = b"".join(bytes([0xC1, n, 0x00, 0x0C]) for n in (0x00, 0x01, 0x22, 0x29, 0x31, 0x46, 0x51, 0x55))
LOST_COMMUNICATION_LOG = "the radar's fault codes: " + " ".join(f"U01{n}-00/0C" for n in ("00", "01", "22", "29", "31", "46", "51", "55"))
RADAR_REPLY_ADDR = 0x18DAF1B0
MUX_SEQUENCE = [*range(1, 11), *range(17, 27), *range(33, 43), *range(49, 59)]

# the messages openpilot sends in the radar's place, with the buses each goes to and how often
ACC_MSGS = {"ACC_CONTROL": 50, "ACC_CONTROL_ON": 50, "ACC_HUD": 10}                                   # to the car
DISPLAY_MSGS = {"RADAR_HUD_CANFD": 10, "BOSCH_SUPPLEMENTAL_CANFD": 1, "RADAR_LEAD": 5, "RADAR_LEAD2": 5,
                "LANE_PATH": 50, "HUD_OBJECTS": 50}                                                   # to the car and the camera


def model_msg(left=-1.75, right=1.75, left_prob=0.9, right_prob=0.9, reach=150.0, leads=()):
  """A stand-in for openpilot's modelV2: straight lane lines at these lateral positions (m, to the right), and leads
  as (distance, lateral to the right, speed, probability)"""
  x = [float(v) for v in np.linspace(0.0, reach, 33)]
  line = lambda y: SimpleNamespace(x=x, y=[y] * len(x))  # noqa: E731
  return SimpleNamespace(
    laneLines=[line(left - 3.5), line(left), line(right), line(right + 3.5)],
    laneLineProbs=[0.0, left_prob, right_prob, 0.0],
    leadsV3=[SimpleNamespace(x=[d], y=[y], v=[v], prob=prob) for d, y, v, prob in leads],
  )


class TestHondaChecksum(unittest.TestCase):
  def test_extended_addresses(self):
    # 8 minus the sum of every nibble of the address and the data, except the checksum's own, plus 10 on the long 29-bit
    # addresses and plus 3 on the two short ones. The expected values here were worked out by hand
    zeros = bytearray(8)
    for address, checksum in [(0x6CD5558, 12), (0x6CD5559, 11), (0xF31AA52, 4), (0xF31AA5C, 10), (0x1A45AA4E, 8),
                              (0x33DA, 14), (0x33DB, 13), (0x1DF, 11)]:
      self.assertEqual(checksum, hondacan.honda_checksum(address, None, zeros), hex(address))
    self.assertEqual(4, hondacan.honda_checksum(0x6CD5558, None, bytearray.fromhex("123456789ABCDEF0")))
    self.assertEqual(4, hondacan.honda_checksum(0x6CD5558, None, bytearray.fromhex("123456789ABCDEFF")))  # its own nibble doesn't count


class TestHondaCanfdLongParams(unittest.TestCase):
  @staticmethod
  def _params(car, alpha_long, pt_addrs=()):
    fingerprint = gen_empty_fingerprint()
    fingerprint[0].update(dict.fromkeys(pt_addrs, 8))
    return interfaces[car].get_params(car, fingerprint, [], alpha_long=alpha_long, is_release=False, docs=False)

  def test_offered_on_every_canfd_honda(self):
    for car in HONDA_BOSCH_CANFD:
      CP = self._params(car, True, (0x1BE,))
      self.assertTrue(CP.alphaLongitudinalAvailable, car)
      self.assertTrue(CP.openpilotLongitudinalControl, car)
      self.assertFalse(CP.pcmCruise, car)
      self.assertEqual(SafetyModel.hondaBosch, CP.safetyConfigs[-1].safetyModel, car)
      self.assertEqual(HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.BOSCH_LONG | HondaSafetyFlags.ALT_BRAKE, CP.safetyConfigs[-1].safetyParam, car)
      self.assertAlmostEqual(0.05, CP.longitudinalActuatorDelay, msg=car)

  def test_off_unless_switched_on(self):
    for car in HONDA_BOSCH_CANFD:
      CP = self._params(car, False, (0x1BE,))
      self.assertTrue(CP.alphaLongitudinalAvailable, car)
      self.assertFalse(CP.openpilotLongitudinalControl, car)
      self.assertTrue(CP.pcmCruise, car)
      self.assertEqual(HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.ALT_BRAKE, CP.safetyConfigs[-1].safetyParam, car)

  def test_gas_command_range(self):
    # the Pilots' is wider, and it is set for those cars alone
    for car in HONDA_BOSCH_CANFD:
      params = CarControllerParams(self._params(car, True))
      if car in (CAR.HONDA_PILOT_4G, CAR.HONDA_PILOT_4G_MMR):
        self.assertEqual([0, 2000], params.BOSCH_GAS_LOOKUP_V)
      else:
        self.assertIs(CarControllerParams.BOSCH_GAS_LOOKUP_V, params.BOSCH_GAS_LOOKUP_V, car)

  def test_supplemental_content(self):
    # the 2026 Pilot's is its own radar's, and it is set for that car alone
    for car in HONDA_BOSCH_CANFD:
      params = CarControllerParams(self._params(car, True))
      if car == CAR.HONDA_PILOT_4G_MMR:
        self.assertEqual((0x00, 0x00), params.BOSCH_SUPPLEMENTAL_CANFD)
      else:
        self.assertEqual((0x01, 0x41), params.BOSCH_SUPPLEMENTAL_CANFD, car)

  def test_learned_values(self):
    car = CAR.HONDA_PILOT_4G_MMR
    for alpha_long in (False, True):
      CP = self._params(car, alpha_long)
      CP_SP = interfaces[car].get_params_sp(CP, car, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release_sp=False, docs=False)
      CI = interfaces[car](CP, CP_SP)
      if not alpha_long:
        # nothing is learned with the car's own cruise, and handing values in changes nothing
        CI.set_learned_values({GAS_FACTOR: 2.0})
        self.assertEqual({}, CI.get_learned_values())
        continue
      self.assertEqual({GAS_OFFSET: 0.0, GAS_FACTOR: 1.0, WIND_FACTOR: 1.0}, CI.get_learned_values())
      # a saved value is used. A value that was never saved keeps its start value, and other names are ignored
      CI.set_learned_values({GAS_OFFSET: 0.1, GAS_FACTOR: 1.5, WIND_FACTOR: None, "SomethingElse": 3.0})
      self.assertEqual({GAS_OFFSET: 0.1, GAS_FACTOR: 1.5, WIND_FACTOR: 1.0}, CI.get_learned_values())
      # what is handed out is a copy
      CI.get_learned_values()[GAS_FACTOR] = 9.0
      self.assertEqual(1.5, CI.get_learned_values()[GAS_FACTOR])


def fault_code_logs(logs):
  return [record.getMessage() for record in logs.records if "fault codes" in record.getMessage()]


class DiagnosticRadar:
  """The radar's side of the diagnostic requests, answering as the 2026 Pilot's does"""

  def __init__(self, stored=b"", unanswered=()):
    self.stored = stored            # four bytes per code
    self.unanswered = unanswered    # the requests it gives no answer to, by their first byte
    self.sent = []                  # every frame the car code sent
    self.answers = []
    self.rest = []

  def can_send(self, msgs):
    for addr, dat, bus in msgs:
      self.sent.append((addr, bytes(dat), bus))
      request = bytes(dat)[1:1 + dat[0]] if dat[0] < 8 else b""
      if (addr, bytes(dat), bus) == (RADAR_ADDR, GO_AHEAD, 0):
        self.answers += self.rest
      elif (addr, bus) != (RADAR_ADDR, 0) or request[0] in self.unanswered:
        continue
      elif request == b"\x19\x02\x0f":
        answer = b"\x59\x02\x0f" + self.stored
        if len(answer) < 8:
          self.answers.append(bytes([len(answer)]) + answer)
        else:
          self.answers.append(bytes([0x10, len(answer)]) + answer[:6])
          self.rest = [bytes([0x21 + i // 7]) + answer[6 + i:13 + i] for i in range(0, len(answer) - 6, 7)]
      elif request == b"\x10\x03":
        self.answers.append(b"\x06\x50\x03\x00\x32\x01\xf4")
      elif request == b"\x14\xff\xff\xff":
        self.stored = b""
        self.answers += [b"\x03\x7f\x14\x78", b"\x01\x54"]  # "wait", then done

  def can_recv(self, wait_for_one=False):
    answers, self.answers = self.answers, []
    return [[SimpleNamespace(address=RADAR_REPLY_ADDR, dat=dat.ljust(8, b"\x55"), src=0) for dat in answers]]

  def requests(self):
    return [dat for _, dat, _ in self.sent]


class TestRadarFaultCodes(unittest.TestCase):
  def _log(self, radar):
    with self.assertLogs(carlog, "WARNING") as logs:
      answered = log_radar_fault_codes(radar.can_recv, radar.can_send, 0)
    return answered, fault_code_logs(logs)

  def _clear(self, radar):
    with self.assertLogs(carlog, "WARNING") as logs:
      clear_radar_fault_codes(radar.can_recv, radar.can_send, 0)
    return fault_code_logs(logs)[-1]

  def test_names(self):
    for code, name in ((b"\xc1\x00\x00", "U0100-00"), (b"\xc4\x02\x68", "U0402-68"), (b"\x01\x71\x00", "P0171-00"),
                       (b"\x51\x23\x4b", "C1123-4B"), (b"\xa2\x34\x15", "B2234-15")):
      self.assertEqual(name, fault_code_name(code))

  def test_the_stored_codes_are_written_to_the_log(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    self.assertEqual((True, [LOST_COMMUNICATION_LOG]), self._log(radar))
    self.assertEqual([READ_FAULT_CODES, GO_AHEAD], radar.requests())
    self.assertEqual({(RADAR_ADDR, 0)}, {(addr, bus) for addr, _, bus in radar.sent})
    self.assertEqual(LOST_COMMUNICATION, radar.stored)

  def test_one_code_and_none(self):
    self.assertEqual((True, ["the radar's fault codes: C1123-4B/2F"]), self._log(DiagnosticRadar(b"\x51\x23\x4b\x2f")))
    self.assertEqual((True, ["the radar's fault codes: none"]), self._log(DiagnosticRadar()))

  def test_no_answer_to_the_read(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION, unanswered=(0x19,))
    self.assertEqual((False, ["the radar's fault codes were not read"]), self._log(radar))
    self.assertEqual([READ_FAULT_CODES], radar.requests())

  def test_the_radar_and_no_other_module(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    self.assertEqual("the radar's fault codes are cleared", self._clear(radar))
    self.assertEqual([(RADAR_ADDR, EXTENDED_SESSION, 0), (RADAR_ADDR, CLEAR_FAULT_CODES, 0)], radar.sent)
    self.assertEqual(b"", radar.stored)

  def test_no_answer_to_the_clearing(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION, unanswered=(0x14,))
    self.assertEqual("the radar gave no answer to clearing its fault codes", self._clear(radar))
    self.assertEqual([EXTENDED_SESSION, CLEAR_FAULT_CODES], radar.requests())

  def test_gives_up_without_a_reply(self):
    radar = DiagnosticRadar(unanswered=(0x10,))
    self.assertEqual("the radar's fault codes were not cleared", self._clear(radar))
    self.assertEqual([EXTENDED_SESSION] * 10, radar.requests())


class TestTick(unittest.TestCase):
  def test_once_per_reference(self):
    tick = Tick(3)
    arrived = [True, False, False, False, False, False, True, False, True, False, False, False, False]
    self.assertEqual([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0], [int(tick.update(a)) for a in arrived])


class TestRadarStandIn(unittest.TestCase):
  def test_mux_sequence(self):
    stand_in = RadarStandIn(CANPacker(DBC[CAR.HONDA_PILOT_4G_MMR][Bus.pt]), SimpleNamespace(pt=0, camera=2), CarControllerParams)
    self.assertEqual(MUX_SEQUENCE * 2, [stand_in.next_mux() for _ in range(80)])


class TestGasBrake(unittest.TestCase):
  def setUp(self):
    self.gas_brake = GasBrake(CarControllerParams)
    self.frame = 0

  def _update(self, accel, v_ego=0.0, a_ego=0.0, state=LongCtrlState.off, active=True, pitch=0.0, gas_pressed=False, brake_pressed=False, n=1):
    CC = SimpleNamespace(orientationNED=[0.0, pitch, 0.0], longActive=active, actuators=SimpleNamespace(accel=accel, longControlState=state))
    CS = SimpleNamespace(out=SimpleNamespace(vEgo=v_ego, aEgo=a_ego, gasPressed=gas_pressed, brakePressed=brake_pressed))
    for _ in range(n):
      self.gas_brake.update(CC, CS, self.frame)
      self.gas_brake.update(CC, CS, self.frame + 1)  # the frame in between changes nothing
      self.frame += 2
    return self.gas_brake

  def test_acceleration_within_the_limits(self):
    for accel, expected in [(-5.0, -3.5), (-3.5, -3.5), (-1.0, -1.0), (0.0, 0.0), (1.5, 1.5), (2.0, 2.0), (3.0, 2.0)]:
      self.assertEqual(expected, self._update(accel).accel)
    self.assertEqual(0.0, self._update(1.5, active=False).accel)

  def test_gas_from_the_pedal_force(self):
    # half the largest pedal force is half the largest gas command, reached in steps
    gas = [self._update(1.0).gas for _ in range(20)]
    self.assertEqual([float(min(GAS_STEP_MAX * (i + 1), 800)) for i in range(20)], gas)
    self.assertEqual(1.0, self.gas_brake.gas_force)
    # it falls at once
    self.assertEqual(400.0, self._update(0.5).gas)
    self.assertEqual(0.0, self._update(-1.0).gas)
    self.assertEqual(-1.0, self.gas_brake.gas_force)
    self.assertEqual(float(CarControllerParams.BOSCH_GAS_LOOKUP_V[-1]), self._update(5.0, n=100).gas)

  def test_gas_holds_speed_against_wind_and_slope(self):
    level = self._update(0.0, v_ego=30.0, n=100).gas_force
    self.assertAlmostEqual(float(np.interp(30.0, [22.4, 31.3], [0.136, 0.267])), level)
    self.assertLess(self._update(0.0, v_ego=15.0).gas_force, level)
    uphill = self._update(0.0, v_ego=30.0, pitch=0.05).gas_force
    self.assertAlmostEqual(level + math.sin(0.05) * 9.81, uphill, places=3)
    self.assertLess(self._update(0.0, v_ego=30.0, pitch=-0.05).gas_force, 0.0)  # downhill: braking

    # the learned values: more wind, an offset, and a factor on the whole
    self.gas_brake.set_learned({WIND_FACTOR: 2.0, GAS_OFFSET: 0.25, GAS_FACTOR: 1.5})
    force = self._update(0.0, v_ego=30.0, n=100).gas_force
    self.assertAlmostEqual(2.0 * level + 0.25, force)
    self.assertAlmostEqual(force * 1.5 / 2.0 * 1600, self.gas_brake.gas)

  def test_more_braking_at_low_speed_when_the_car_slows_too_little(self):
    # below 3 m/s, braking is added for as long as the car slows less than asked, up to 2 m/s^2
    self.assertAlmostEqual(-0.5 - 0.5 / 50, self._update(-0.5, v_ego=2.0, a_ego=0.0).accel)
    self.assertAlmostEqual(-1.0, self._update(-0.5, v_ego=2.0, a_ego=0.0, n=49).accel)
    self.assertAlmostEqual(-2.5, self._update(-0.5, v_ego=2.0, a_ego=0.0, n=500).accel)
    # the extra braking is reduced when the car slows more than asked, and it never becomes less braking than asked
    self.assertAlmostEqual(-2.0, self._update(-0.5, v_ego=2.0, a_ego=-1.0, n=50).accel)
    self.assertAlmostEqual(-0.5, self._update(-0.5, v_ego=2.0, a_ego=-1.0, n=500).accel)

    # released at 1 m/s^2 per second once it no longer applies, which is when the car is faster, stopped or accelerating
    for kwargs in ({"accel": -0.5, "v_ego": 3.0}, {"accel": -0.5, "v_ego": 0.0}, {"accel": 0.5, "v_ego": 2.0}):
      self.assertAlmostEqual(-1.5, self._update(-0.5, v_ego=2.0, a_ego=0.0, n=100).accel)
      wanted = kwargs["accel"]
      self.assertAlmostEqual(wanted - 1.0 + 0.02, self._update(**kwargs).accel)
      self.assertAlmostEqual(wanted - 0.5, self._update(**kwargs, n=24).accel)
      self.assertAlmostEqual(wanted, self._update(**kwargs, n=25).accel)
      self.assertAlmostEqual(wanted, self._update(**kwargs, n=25).accel)

  def test_no_braking_builds_up_while_not_active(self):
    # driven by hand at low speed, the car doesn't do what a request of zero would ask for. None of that is carried into
    # the next engagement
    self._update(0.0, v_ego=2.0, a_ego=1.0, active=False, n=500)
    self.assertEqual(0.0, self.gas_brake.accel)
    self.assertAlmostEqual(-0.5, self._update(-0.5, v_ego=2.0, a_ego=-0.5).accel)

    # and what had built up is dropped when openpilot stops controlling the speed
    self.assertAlmostEqual(-1.5, self._update(-0.5, v_ego=2.0, a_ego=0.0, n=100).accel)
    self._update(0.0, v_ego=2.0, a_ego=0.0, active=False)
    self.assertAlmostEqual(-0.5, self._update(-0.5, v_ego=2.0, a_ego=-0.5).accel)

  def test_braking_builds_slowly_while_stopping(self):
    accels = [self._update(-2.0, state=LongCtrlState.stopping).accel for _ in range(50)]
    self.assertTrue(np.allclose([-0.002 * (i + 1) for i in range(50)], accels))
    self.assertEqual(50, self.gas_brake.stopping_counter)
    # not limited in any other state, and the count of stopping frames starts again
    self.assertEqual(-2.0, self._update(-2.0, state=LongCtrlState.pid).accel)
    self.assertEqual(0, self.gas_brake.stopping_counter)
    # nor when less braking is asked for
    self.assertEqual(-1.0, self._update(-1.0, state=LongCtrlState.stopping).accel)
    self.assertEqual(1, self.gas_brake.stopping_counter)
    self.assertEqual(0, self._update(0.5, state=LongCtrlState.stopping).stopping_counter)

  def test_learns_only_under_speed_control(self):
    start = dict(self.gas_brake.learned)
    for kwargs in ({"state": LongCtrlState.off}, {"state": LongCtrlState.stopping}, {"state": LongCtrlState.starting},
                   {"state": LongCtrlState.pid, "gas_pressed": True}):
      self._update(1.0, v_ego=20.0, a_ego=0.0, n=100, **kwargs)
      self.assertEqual(start, self.gas_brake.learned)
    self._update(1.0, v_ego=20.0, a_ego=0.0, state=LongCtrlState.pid)
    self.assertNotEqual(start, self.gas_brake.learned)

  def test_learns_from_the_car_falling_short_or_overshooting(self):
    learned = self.gas_brake.learned
    # the car accelerates less than asked, so more gas and more wind next time
    self._update(1.0, v_ego=20.0, a_ego=0.5, state=LongCtrlState.pid, n=10)
    self.assertGreater(learned[GAS_FACTOR], 1.0)
    self.assertGreater(learned[WIND_FACTOR], 1.0)
    self.assertEqual(0.0, learned[GAS_OFFSET])  # only near zero pedal force
    # more than asked, so less
    factor, wind = learned[GAS_FACTOR], learned[WIND_FACTOR]
    self._update(1.0, v_ego=20.0, a_ego=1.5, state=LongCtrlState.pid, n=10)
    self.assertLess(learned[GAS_FACTOR], factor)
    self.assertLess(learned[WIND_FACTOR], wind)

    # the offset is learned where the pedal force is about zero, and only while moving
    self._update(-0.1, v_ego=0.5, a_ego=-0.5, state=LongCtrlState.pid, n=10)
    self.assertEqual(0.0, learned[GAS_OFFSET])
    self._update(-0.1, v_ego=5.0, a_ego=-0.5, state=LongCtrlState.pid, n=10)
    self.assertGreater(learned[GAS_OFFSET], 0.0)

  def test_learned_values_stay_within_bounds(self):
    learned = self.gas_brake.learned
    self._update(0.3, v_ego=40.0, a_ego=-3.0, state=LongCtrlState.pid, n=100000)
    self.assertEqual((3.0, 3.0), (learned[GAS_FACTOR], learned[WIND_FACTOR]))
    self._update(-0.05, v_ego=5.0, a_ego=-3.0, state=LongCtrlState.pid, n=1000)
    self.assertEqual(0.4, learned[GAS_OFFSET])
    self._update(0.3, v_ego=40.0, a_ego=3.0, state=LongCtrlState.pid, n=100000)
    self.assertEqual((0.01, 0.1), (learned[GAS_FACTOR], learned[WIND_FACTOR]))
    self._update(-0.45, v_ego=5.0, a_ego=3.0, state=LongCtrlState.pid, n=1000)
    self.assertEqual(0.0, learned[GAS_OFFSET])

  def test_values_handed_in_are_held_to_the_same_bounds(self):
    learned = self.gas_brake.learned
    self.gas_brake.set_learned({GAS_OFFSET: 5.0, GAS_FACTOR: 50.0, WIND_FACTOR: -1.0})
    self.assertEqual({GAS_OFFSET: 0.4, GAS_FACTOR: 3.0, WIND_FACTOR: 0.1}, learned)
    self.gas_brake.set_learned({GAS_OFFSET: -0.2, GAS_FACTOR: 0.0, WIND_FACTOR: 7.0})
    self.assertEqual({GAS_OFFSET: 0.0, GAS_FACTOR: 0.01, WIND_FACTOR: 3.0}, learned)
    # a value that is not a number is not used
    self.gas_brake.set_learned({GAS_OFFSET: math.nan, GAS_FACTOR: math.inf, WIND_FACTOR: 1.2})
    self.assertEqual({GAS_OFFSET: 0.0, GAS_FACTOR: 0.01, WIND_FACTOR: 1.2}, learned)

  def test_wind_factor_not_lowered_while_braking(self):
    learned = self.gas_brake.learned
    self._update(1.0, v_ego=30.0, a_ego=0.5, state=LongCtrlState.pid, n=10)
    wind = learned[WIND_FACTOR]
    # while braking, the car slowing less than asked says nothing about the wind
    self._update(-1.0, v_ego=30.0, a_ego=-0.5, state=LongCtrlState.pid, n=50)
    self.assertEqual(wind, learned[WIND_FACTOR])
    # while braking, when the car slows more than asked, the wind factor may still rise
    self._update(-1.0, v_ego=30.0, a_ego=-1.5, state=LongCtrlState.pid, n=50)
    self.assertGreater(learned[WIND_FACTOR], wind)

  def test_nothing_rises_at_full_pedal_force(self):
    learned = self.gas_brake.learned
    self._update(1.0, v_ego=30.0, a_ego=0.5, state=LongCtrlState.pid, n=10)
    factor, wind = learned[GAS_FACTOR], learned[WIND_FACTOR]
    # more can't be asked of the engine, so falling short there teaches nothing
    self._update(2.0, v_ego=30.0, a_ego=0.5, state=LongCtrlState.pid, n=50)
    self.assertEqual((factor, wind), (learned[GAS_FACTOR], learned[WIND_FACTOR]))
    # but they may fall
    self._update(2.0, v_ego=30.0, a_ego=2.5, state=LongCtrlState.pid, n=50)
    self.assertLess(learned[GAS_FACTOR], factor)
    self.assertLess(learned[WIND_FACTOR], wind)

  def test_pitch_followed_on_every_frame(self):
    CC = SimpleNamespace(orientationNED=[0.0, 0.05, 0.0], longActive=True, actuators=SimpleNamespace(accel=0.0, longControlState=LongCtrlState.off))
    CS = SimpleNamespace(out=SimpleNamespace(vEgo=0.0, aEgo=0.0, gasPressed=False, brakePressed=False))
    self.gas_brake.update(CC, CS, 1)  # a frame without a gas and brake step
    self.assertEqual(0.0, self.gas_brake.gas_force)
    CC.orientationNED = []            # the orientation is no longer known, so the last one stays
    self.gas_brake.update(CC, CS, 2)
    self.assertAlmostEqual(math.sin(0.05) * 9.81, self.gas_brake.gas_force, places=3)


class TestDashLane(unittest.TestCase):
  def setUp(self):
    self.lane = DashLane()

  def _assert_idle(self):
    # what the radar sends when it draws no lane: six points on the car's center line
    self.assertEqual([0] * IDLE_POINTS + [NO_POINT] * (POINTS - IDLE_POINTS), self.lane.offsets)
    self.assertEqual(IDLE_POINTS, self.lane.length)

  def test_no_lane(self):
    self._assert_idle()
    for model in (None, model_msg(left_prob=0.2, right_prob=0.2), SimpleNamespace(laneLines=[], laneLineProbs=[], leadsV3=[])):
      self.lane.update(model, 20.0)
      self._assert_idle()
      self.assertEqual((False, False), (self.lane.left_line, self.lane.right_line))
    # with lines that end before the last point's distance there is nothing to draw either, and no line is reported
    self.lane.update(model_msg(reach=90.0), 20.0)
    self._assert_idle()
    self.assertEqual((False, False), (self.lane.left_line, self.lane.right_line))

  def test_no_lane_from_values_that_are_not_numbers(self):
    for bad in (math.nan, math.inf, -math.inf):
      for field in ("x", "y"):
        for line in (1, 2):
          # a lane that was being drawn must not leave anything behind either
          self.lane.update(model_msg(), 20.0)
          model = model_msg()
          getattr(model.laneLines[line], field)[5] = bad
          self.lane.update(model, 20.0)
          self._assert_idle()
          self.assertEqual((False, False), (self.lane.left_line, self.lane.right_line))
    self.lane.update(model_msg(), 20.0)
    self.assertEqual((True, True), (self.lane.left_line, self.lane.right_line))
    self.assertEqual(MAX_POINTS, self.lane.length)

  def test_centered_lane(self):
    self.lane.update(model_msg(), 10.0)
    length = round(6.74 + 0.862 * 10.0)
    self.assertEqual([0] * length + [NO_POINT] * (POINTS - length), self.lane.offsets)
    self.assertEqual((length, True, True), (self.lane.length, self.lane.left_line, self.lane.right_line))

  def test_length_grows_with_speed(self):
    lengths = []
    for v_ego in (0.0, 5.0, 10.0, 15.0, 20.0, 40.0):
      self.lane.update(model_msg(), v_ego)
      lengths.append(self.lane.length)
      self.assertEqual(lengths[-1], self.lane.offsets.index(NO_POINT))
    self.assertEqual([7, 11, 15, 20, MAX_POINTS, MAX_POINTS], lengths)

  def test_offsets_at_the_radars_scale(self):
    # the lane's center 0.5 m to the right of the car gives negative offsets, growing with the distance as the radar's do
    self.lane.update(model_msg(left=-1.25, right=2.25), 40.0)
    expected = [int(v) for v in np.round(-GAIN[:MAX_POINTS] * 0.5)]
    self.assertEqual(expected, self.lane.offsets[:MAX_POINTS])
    self.assertEqual(-15, expected[0])   # 2 m ahead
    self.assertLess(expected[-1], -17)   # 57 m ahead
    self.assertAlmostEqual(2.0, DISTANCES[0])
    self.assertAlmostEqual(100.0, DISTANCES[-1])
    # to the left: positive
    lane = DashLane()
    lane.update(model_msg(left=-2.25, right=1.25), 40.0)
    self.assertEqual([-v for v in expected], lane.offsets[:MAX_POINTS])

  def test_one_line(self):
    # with one line trusted the center is half a lane from it
    for kwargs, left, right in (({"right_prob": 0.05, "left": -HALF_LANE - 0.5}, True, False), ({"left_prob": 0.05, "right": HALF_LANE - 0.5}, False, True)):
      lane = DashLane()
      lane.update(model_msg(**kwargs), 40.0)
      self.assertEqual((left, right), (lane.left_line, lane.right_line))
      self.assertEqual([int(v) for v in np.round(GAIN[:MAX_POINTS] * 0.5)], lane.offsets[:MAX_POINTS])

  def test_line_stays_trusted_at_lower_confidence(self):
    for prob, trusted in [(0.2, False), (0.25, True), (0.15, True), (0.1, True), (0.09, False), (0.2, False)]:
      self.lane.update(model_msg(left_prob=prob), 10.0)
      self.assertEqual((trusted, True), (self.lane.left_line, self.lane.right_line), prob)

  def test_lines_lost_together_have_to_be_seen_well_again(self):
    self.lane.update(model_msg(), 10.0)
    for model in (model_msg(left_prob=0.05, right_prob=0.05), None):
      self.lane.update(model, 10.0)
      self.assertEqual((False, False), (self.lane.left_line, self.lane.right_line))
      # the lower probability keeps a line, it doesn't bring one back
      self.lane.update(model_msg(left_prob=0.15, right_prob=0.15), 10.0)
      self.assertEqual((False, False), (self.lane.left_line, self.lane.right_line))
      self._assert_idle()
      self.lane.update(model_msg(left_prob=0.3, right_prob=0.3), 10.0)
      self.assertEqual((True, True), (self.lane.left_line, self.lane.right_line))

  def test_moves_gradually(self):
    self.lane.update(model_msg(), 40.0)
    # the lane jumps 3 m to the left. Each point moves a limited step per update, the far ones for longer
    shifted = model_msg(left=-4.75, right=-1.25)
    target = [int(v) for v in np.round(GAIN[:MAX_POINTS] * 3.0)]
    previous = self.lane.offsets[:MAX_POINTS]
    for i in range(1, 8):
      self.lane.update(shifted, 40.0)
      offsets = self.lane.offsets[:MAX_POINTS]
      self.assertEqual([min(round(SLEW_STEP * i), t) for t in target], offsets)
      self.assertTrue(all(0 <= now - before <= math.ceil(SLEW_STEP) for now, before in zip(offsets, previous, strict=True)))
      previous = offsets
    # after the lane was gone, the next one is drawn where it is
    self.lane.update(None, 40.0)
    self.lane.update(shifted, 40.0)
    self.assertEqual(target, self.lane.offsets[:MAX_POINTS])

  def test_offsets_fit_the_signal(self):
    self.lane.update(model_msg(left=-100.0, right=-60.0), 40.0)
    self.assertEqual([2046] * MAX_POINTS, self.lane.offsets[:MAX_POINTS])
    lane = DashLane()
    lane.update(model_msg(left=60.0, right=100.0), 40.0)
    self.assertEqual([-2046] * MAX_POINTS, lane.offsets[:MAX_POINTS])


class TestDashObjects(unittest.TestCase):
  def setUp(self):
    self.objects = DashObjects()
    self.now = 100.0

  def _update(self, leads, slot=0, dt=0.02):
    self.now += dt
    leads = [Lead(prob >= 0.5, d, y, v, prob) for d, y, v, prob in leads]
    return self.objects.update(leads + [Lead()] * (3 - len(leads)), slot, self.now)

  def test_leads_from_model(self):
    self.assertEqual([Lead()] * 3, leads_from_model(None, 20.0))
    model = model_msg(leads=[(30.0, 0.5, 18.0, 0.9), (40.0, -1.0, 25.0, 0.4)])
    leads = leads_from_model(model, 20.0)
    # distance, lateral to the left, speed relative to the car's
    self.assertEqual([Lead(True, 30.0, -0.5, -2.0, 0.9), Lead(False, 40.0, 1.0, 5.0, 0.4), Lead()], leads)

  def test_no_lead_from_values_that_are_not_numbers(self):
    good = (30.0, 0.5, 18.0, 0.9)
    for bad in (math.nan, math.inf, -math.inf):
      for i in range(4):
        model = model_msg(leads=[good[:i] + (bad,) + good[i + 1:], good])
        leads = leads_from_model(model, 20.0)
        self.assertEqual([Lead(), Lead(True, 30.0, -0.5, -2.0, 0.9), Lead()], leads, (bad, i))
        # and the dash's frame can be made from them, whichever slot is due
        for slot in range(3):
          self.now += 0.02
          self.objects.update(leads, slot, self.now)

  def test_lateral_scale_and_rotation(self):
    self.assertAlmostEqual(0.35 * 29.777 / 6.2926, lateral_scale(2.0), places=3)
    self.assertEqual(lateral_scale(2.0), lateral_scale(0.0))
    self.assertEqual(lateral_scale(100.0), lateral_scale(150.0))
    self.assertGreater(lateral_scale(40.0), lateral_scale(100.0))
    # a car to the left is drawn turned to the left, a step per 1.5 m, at most 6
    self.assertEqual([0, 0, -1, -2, -6, -6], [rotation(y) for y in (0.0, 0.7, 0.8, 3.0, 9.0, 30.0)])
    self.assertEqual([0, 1, 2, 6], [rotation(y) for y in (-0.7, -0.8, -3.0, -30.0)])

  def test_empty_slots(self):
    for slot in range(10):
      self.assertIsNone(self._update([], slot))
    for slot in range(1, 10):
      self.assertIsNone(self._update([(30.0, 0.0, 0.0, 0.9)], slot))

  def test_lead_in_slot_0(self):
    lead = self._update([(30.0, 1.0, 0.0, 0.9)])
    self.assertEqual({"OBJECT_ID": 1, "IS_LEAD_CAR": 1, "CAR_TYPE": CAR_OBJECT, "ROTATION": -1, "LONG_DIST": 30.0,
                      "LAT_DIST": lateral_scale(30.0) * 1.0}, lead)
    # the same car keeps its ID
    for _ in range(200):
      lead = self._update([(30.0, 1.0, 0.0, 0.9)])
    self.assertEqual((1, 1), (lead["OBJECT_ID"], lead["IS_LEAD_CAR"]))
    self.assertAlmostEqual(30.0, lead["LONG_DIST"])

  def test_lead_drawn_through_a_dip_in_confidence(self):
    self.assertIsNone(self._update([(30.0, 0.0, 0.0, 0.45)]))
    self.assertIsNotNone(self._update([(30.0, 0.0, 0.0, 0.5)]))
    self.assertIsNotNone(self._update([(30.0, 0.0, 0.0, 0.35)]))
    # below that it is carried on at its relative speed for a moment, then gone
    held = self._update([(30.0, 0.0, -5.0, 0.9)])
    for _ in range(round(LEAD_HOLD_TIME / 0.02) - 1):
      held = self._update([(30.0, 0.0, -5.0, 0.1)])
      self.assertIsNotNone(held)
    self.assertLess(held["LONG_DIST"], 30.0)
    self.assertEqual(1, held["OBJECT_ID"])
    self.assertIsNone(self._update([(30.0, 0.0, -5.0, 0.1)], dt=0.05))
    # a lead after that is a new car
    self.assertEqual(1, self._update([(50.0, 0.0, 0.0, 0.9)])["OBJECT_ID"])

  def test_new_id_when_the_lead_changes(self):
    for _ in range(100):
      self.assertEqual(1, self._update([(30.0, 0.0, 0.0, 0.9)])["OBJECT_ID"])
    # another car: the distance jumps
    new = self._update([(60.0, 0.0, 0.0, 0.9)])
    self.assertEqual((2, 60.0), (new["OBJECT_ID"], new["LONG_DIST"]))
    # no more than one new ID per 1.5 s, however the distance jumps
    self.assertEqual(2, self._update([(20.0, 0.0, 0.0, 0.9)])["OBJECT_ID"])
    for _ in range(100):
      self._update([(20.0, 0.0, 0.0, 0.9)])
    self.assertEqual(3, self._update([(60.0, 0.0, 0.0, 0.9)])["OBJECT_ID"])

  def test_ids_wrap(self):
    identity = CarIdentity()
    ids = []
    for i in range(2 * MAX_OBJECT_ID):
      ids.append(identity.update(True, 30.0, 0.0, float(i)))
      identity.update(False, 0.0, 0.0, float(i) + 0.5)
    self.assertEqual([1] * (2 * MAX_OBJECT_ID), ids)  # a lead that was gone starts at 1 again
    # at 50 Hz, with another car every 2 s
    ids = [identity.update(True, 30.0 + 20.0 * ((i // 100) % 2), 0.0, 100.0 + 0.02 * i) for i in range(2 * MAX_OBJECT_ID * 100)]
    self.assertEqual([*range(1, MAX_OBJECT_ID + 1), *range(1, MAX_OBJECT_ID + 1)], ids[::100])
    self.assertEqual(2 * MAX_OBJECT_ID - 1, sum(a != b for a, b in zip(ids, ids[1:], strict=False)))

  def test_position_steadied(self):
    smoother = Smoother()
    self.assertEqual((30.0, 1.0), smoother.update(30.0, 1.0, 0.0, 1, 0.0))
    # one bad measurement barely moves it
    d, y = smoother.update(40.0, 3.0, 0.0, 1, 0.02)
    self.assertLess(d - 30.0, 0.1)
    self.assertLess(y - 1.0, 0.1)
    # real movement isn't delayed, because the distance follows the relative speed
    smoother = Smoother()
    smoother.update(30.0, 0.0, -10.0, 1, 0.0)
    for i in range(1, 51):
      d, _ = smoother.update(30.0 - 10.0 * 0.02 * i, 0.0, -10.0, 1, 0.02 * i)
    self.assertAlmostEqual(20.0, d, places=6)
    # another car, so no smoothing from the last one's position
    self.assertEqual((80.0, -2.0), smoother.update(80.0, -2.0, 0.0, 2, 1.02))

  def test_other_cars(self):
    lead, ahead, beside = (30.0, 0.0, 0.0, 0.9), (60.0, 0.2, 0.0, 0.9), (31.0, 3.5, 0.0, 0.9)
    # the model's further predictions are drawn where they are another car, which means far from every car already drawn
    self.assertEqual(2, self._update([lead, ahead, beside], 1)["OBJECT_ID"])
    other = self._update([lead, ahead, beside], 2)
    self.assertEqual((3, 0, CAR_OBJECT), (other["OBJECT_ID"], other["IS_LEAD_CAR"], other["CAR_TYPE"]))
    self.assertAlmostEqual(31.0, other["LONG_DIST"], places=1)
    self.assertEqual(1, self._update([lead, ahead, beside], 0)["OBJECT_ID"])
    # the same car as the lead, or as each other, is not drawn twice
    self.assertIsNone(self._update([lead, (32.0, 0.5, 0.0, 0.9), beside], 1))
    self.assertIsNone(self._update([lead, ahead, (62.0, 1.0, 0.0, 0.9)], 2))
    # not confident enough
    self.assertIsNone(self._update([lead, (60.0, 0.2, 0.0, 0.4), beside], 1))
    # without a lead the others are still drawn, never as the lead
    objects = DashObjects()
    self.assertIsNone(objects.update([Lead(), Lead(True, 60.0, 0.2, 0.0, 0.9), Lead()], 0, 1.0))
    other = objects.update([Lead(), Lead(True, 60.0, 0.2, 0.0, 0.9), Lead()], 1, 1.02)
    assert other is not None
    self.assertEqual((1, 0), (other["OBJECT_ID"], other["IS_LEAD_CAR"]))

  def test_ids_never_shared(self):
    lead, ahead, beside = (30.0, 0.0, 0.0, 0.9), (60.0, 0.2, 0.0, 0.9), (31.0, 3.5, 0.0, 0.9)
    for i in range(400):
      # the lead changes every two seconds, the others stay
      leads = [(30.0 + 25.0 * ((i // 100) % 2), 0.0, 0.0, 0.9), (90.0, 0.2, 0.0, 0.9), (31.0, 3.5, 0.0, 0.9)] if i >= 100 else [lead, ahead, beside]
      ids = [obj["OBJECT_ID"] for slot in range(3) if (obj := self._update(leads, slot, dt=0.02 if slot == 0 else 0.0)) is not None]
      self.assertEqual(len(ids), len(set(ids)), (i, ids))
      self.assertNotIn(0, ids)

  def test_values_fit_the_signals(self):
    far = self._update([(500.0, 300.0, 0.0, 0.9)])
    self.assertEqual((194.0, 204.7), (far["LONG_DIST"], far["LAT_DIST"]))
    objects = DashObjects()
    near = objects.update([Lead(True, -5.0, -900.0, 0.0, 0.9), Lead(), Lead()], 0, 1.0)
    assert near is not None
    self.assertEqual((0.0, -204.7), (near["LONG_DIST"], near["LAT_DIST"]))


class CanfdLongCarTest(HondaCarTest):
  """
  The 2026 Pilot with openpilot longitudinal: the car code, a radar and a camera that behave as the car's do, and the
  panda's real safety code. The car's frames go to the car code and to the panda, and whatever the car code sends goes
  through the panda.

  As on the car, the panda starts in its diagnostic mode with the relay closed, so the camera's frames are on the car's
  side. Opening the relay sets the car's safety mode, and the panda's 1 Hz tick then starts its check for a radar that
  is still transmitting.
  """
  ALPHA_LONG = True
  PT_ADDRS = (0x1BE,)  # this car has the alternate brake message
  # The panda's tick is not tied to the mode change. The first one comes this many frames after it, anywhere in a
  # second. The check for a radar that is still transmitting starts with the second tick, so here it starts as late as
  # it can
  PANDA_TICK_FRAME = 99

  def _setup(self, car):
    super()._setup(car)
    self.safety = libsafety_py.libsafety
    self.safety.set_current_safety_param_sp(self.CP_SP.safetyParam)
    self._set_safety_mode(SafetyModel.elm327, 0)
    self.relay_open = False
    self.mode_frame = 0
    self.radar_transmitting = True
    self.radar_in_session = False
    self.radar_ignores = 0  # this many requests to stop transmitting go unheard
    self.radar_last_frame = -1
    self.buttons = 0
    self.speed = 0.0  # m/s
    self.cruise_fault = 0
    self.sent = []     # (frame, address, data, bus) of every frame the car code sent
    self.refused = []  # those the panda refused

  def _set_safety_mode(self, model, param):
    self.assertEqual(0, self.safety.set_safety_hooks(model, param))
    self.safety.set_timer(0)

  def _open_relay(self, safety_param=None):
    cfg = self.CP.safetyConfigs[-1]
    self._set_safety_mode(cfg.safetyModel.raw, cfg.safetyParam if safety_param is None else safety_param)
    self.relay_open = True
    self.mode_frame = self.frame
    self.refused = []  # in its diagnostic mode the panda let none of the car code's frames through

  def _car_frames(self):
    make, pt, radar_bus = self.car_packer.make_can_msg, self.CAN.pt, self.CAN.radar
    kph = self.speed * 3.6
    frames = super()._car_frames() + [
      make("ENGINE_DATA", pt, {"XMISSION_SPEED": kph}),
      make("WHEEL_SPEEDS", pt, {f"WHEEL_SPEED_{wheel}": kph for wheel in ("FL", "FR", "RL", "RR")}),
      make("POWERTRAIN_DATA", pt, {}),
      make("SCM_FEEDBACK", pt, {"MAIN_ON": 1}),
      make("BRAKE_MODULE", pt, {"CRUISE_FAULT": self.cruise_fault}),
    ]
    if not self.relay_open:
      frames.append(make("STEERING_CONTROL", pt, {}))  # the camera's
    if self.radar_transmitting and self.frame % 2 == 0:
      frames.append(make("ACC_CONTROL", pt, {"GAS_COMMAND": -30000}))
      self.radar_last_frame = self.frame
    if self.frame % 20 == 0:
      frames.append(make("RADAR_REFERENCE", pt, {}))
    if self.frame % 4 == 2:
      frames.append(make("SCM_BUTTONS", pt, {"CRUISE_BUTTONS": self.buttons, "AMBIENT_LIGHT_MAYBE": 130, "ONES_BOH": 1}))
    for addr, dat, bus in frames:
      self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))

    # the radar's own bus, which the panda has no rule for
    for name, every in (("RADAR_TIMING_1HZ", 100), ("RADAR_TIMING_10HZ", 10), ("RADAR_TIMING_50HZ", 2)):
      if self.frame % every == 0:
        frames.append(make(name, radar_bus, {}))
    return frames

  def _panda_tick(self):
    if self.relay_open and (self.frame - self.mode_frame) % 100 == self.PANDA_TICK_FRAME:
      self.safety.safety_tick()

  def _step(self, CC=None, CC_SP=None):
    self._panda_tick()
    nanos, sendcan = super()._step(CC, CC_SP)
    for addr, dat, bus in sendcan:
      self.sent.append((self.frame - 1, addr, bytes(dat), bus))
      if not self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)):
        # the copy of the car's buttons for the camera is refused until the panda has seen the car's own in its new mode
        if not (addr == 0x296 and self.frame - 1 - self.mode_frame < 4):
          self.refused.append(self.sent[-1])
      elif (addr, bus) == (RADAR_ADDR, self.CAN.pt):
        self._radar_hears(bytes(dat))
    return nanos, sendcan

  def _radar_hears(self, request):
    if request == EXTENDED_SESSION:
      self.radar_in_session = True
    elif request == STOP_TRANSMITTING and self.radar_in_session:
      if self.radar_ignores > 0:
        self.radar_ignores -= 1
      else:
        self.radar_transmitting = False

  def _before_controls(self, frames):
    """The car process before controls start: the car's frames are read and nothing is sent"""
    for _ in range(frames):
      self._panda_tick()
      nanos = int((self.frame + 1) * DT_CTRL * 1e9)
      self.CI.update([(nanos, [CanData(addr, dat, bus) for addr, dat, bus in self._car_frames()])])
      self.frame += 1

  def _run(self, frames, CC=None):
    first = len(self.sent)
    for _ in range(frames):
      self._step(CC)
    return self.sent[first:]

  def _start(self):
    """Up to the radar silenced and openpilot's messages flowing"""
    self._run(100)
    self._open_relay()
    self._run(100)
    self.assertFalse(self.radar_transmitting)
    self.assertEqual([], self.refused)

  def _engage(self):
    """The driver presses and lets go of SET: the panda allows controls"""
    self.buttons = 3
    self._run(8)
    self.buttons = 0
    self._run(8)
    self.assertTrue(self.safety.get_controls_allowed())

  def _addr(self, name):
    return self.car_packer.dbc.name_to_msg[name].address

  def _decoded(self, sent, name, bus):
    addr = self._addr(name)
    return [dict(self._decode(name, bus, addr, dat, int((frame + 1) * DT_CTRL * 1e9)), frame=frame) for frame, a, dat, b in sent if (a, b) == (addr, bus)]

  @staticmethod
  def _long(accel, state=LongCtrlState.pid):
    return structs.CarControl(enabled=True, longActive=True, actuators=structs.CarControl.Actuators(accel=accel, longControlState=state))


class TestHondaCanfdLongStartUp(CanfdLongCarTest):
  def _radar_requests(self, sent):
    return [(frame, dat) for frame, addr, dat, bus in sent if addr == RADAR_ADDR]

  def _in_the_radars_place(self, sent):
    addrs = {self._addr(name) for name in (*ACC_MSGS, *DISPLAY_MSGS)}
    return [(frame, hex(addr), bus) for frame, addr, _, bus in sent if addr in addrs]

  def test_nothing_while_the_relay_is_closed(self):
    # the camera's frames are on the car's side, so the relay is closed, and openpilot leaves the radar alone for as
    # long as it is
    sent = self._run(1000)
    self.assertEqual([], self._radar_requests(sent))
    self.assertEqual([], self._in_the_radars_place(sent))
    self.assertTrue(self.radar_transmitting)

  def test_radar_left_alone_until_the_relay_opens(self):
    # As on the car, the car process has run for seconds when controls start, and the relay opens some time after that.
    # openpilot tells the radar to stop only then, so that its commands, which the panda lets through from that moment
    # on, follow the radar's last without a gap
    self._before_controls(800)
    controls_started = self.frame
    sent = self._run(15)
    self.assertEqual([], self._radar_requests(sent))
    self.assertEqual([], self._in_the_radars_place(sent))

    self._open_relay()
    opened = self.frame
    sent = self._run(100)
    requests = self._radar_requests(sent)
    self.assertEqual(opened - controls_started, 15)
    self.assertEqual([(opened + CAMERA_GONE_FRAMES - 1, EXTENDED_SESSION), (opened + CAMERA_GONE_FRAMES + 4, STOP_TRANSMITTING)], requests[:2])
    self.assertFalse(self.radar_transmitting)
    own = self._in_the_radars_place(sent)
    self.assertEqual(self.radar_last_frame + RADAR_SILENT_FRAMES, own[0][0])
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_radar_silenced_once_the_relay_opens(self):
    self._run(100)
    self._open_relay()
    opened = self.frame
    sent = self._run(300)

    # the session, then the request, a few frames after the camera's last frame on the car's side
    requests = self._radar_requests(sent)
    session_frame = opened + CAMERA_GONE_FRAMES - 1
    self.assertEqual([(session_frame, EXTENDED_SESSION), (session_frame + 5, STOP_TRANSMITTING)], requests[:2])
    self.assertFalse(self.radar_transmitting)

    # openpilot's gas and brake command takes over within two of the radar's periods, and nothing overlaps the radar
    own = self._in_the_radars_place(sent)
    self.assertEqual(self.radar_last_frame + RADAR_SILENT_FRAMES, own[0][0])
    self.assertTrue((own[0][0], hex(self._addr("ACC_CONTROL")), self.CAN.pt) in own)
    self.assertLessEqual(own[0][0] - self.radar_last_frame, 4)

    # from then on only tester present, every 100 ms, which keeps the radar silent
    self.assertEqual([TESTER_PRESENT] * 28, [dat for _, dat in requests[2:]])
    self.assertEqual({10}, {b - a for (a, _), (b, _) in zip(requests[2:], requests[3:], strict=False)})

    # the panda let everything through, and its check for a radar that still transmits found none
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def _requests_to_a_radar_that_ignores(self, ignored):
    self.radar_ignores = ignored
    self._run(100)
    self._open_relay()
    requests = self._radar_requests(self._run(140))
    first = requests[0][0]
    expected = [(first + 40 * i + offset, dat) for i in range(ignored + 1) for offset, dat in ((0, EXTENDED_SESSION), (5, STOP_TRANSMITTING))]
    self.assertEqual(expected, requests[:len(expected)])
    return requests[len(expected):]

  def test_request_repeated_until_the_radar_is_silent(self):
    # the second request goes out 0.5 s after the relay opened, before the panda's check can have started
    later = self._requests_to_a_radar_that_ignores(1)
    self.assertFalse(self.radar_transmitting)
    self.assertEqual({TESTER_PRESENT}, {dat for _, dat in later})
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_third_request_is_before_the_pandas_check(self):
    # The panda's check for a radar that still transmits starts with its second tick after the mode change, 1 to 2 s
    # after it, and a radar heard then is treated as a relay fault. The third request goes out 0.9 s after the relay
    # opened, so a radar that ignores two is silenced before the check, wherever the tick falls
    later = self._requests_to_a_radar_that_ignores(2)
    self.assertFalse(self.radar_transmitting)
    self.assertEqual({TESTER_PRESENT}, {dat for _, dat in later})
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_radar_left_alone_if_the_panda_refuses(self):
    # a panda that doesn't allow openpilot longitudinal stays in the stock mode. It refuses the requests, the radar
    # keeps transmitting, and openpilot sends nothing in its place
    self._run(100)
    self._open_relay(HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.ALT_BRAKE)
    sent = self._run(300)
    self.assertTrue(self.radar_transmitting)
    self.assertEqual([], self._in_the_radars_place(sent))
    self.assertEqual({hex(RADAR_ADDR)}, {hex(addr) for _, addr, _, _ in self.refused})

  def test_relay_counts_as_open_without_a_camera(self):
    # The camera was never seen on the car's side, so it can't show the relay opening. The relay then counts as open
    # after half a second of controls, which is in time for the panda's check for a radar that still transmits
    self._open_relay()
    requests = self._radar_requests(self._run(RELAY_OPEN_CONTROL_FRAMES + 20))
    self.assertEqual([(RELAY_OPEN_CONTROL_FRAMES, EXTENDED_SESSION), (RELAY_OPEN_CONTROL_FRAMES + 5, STOP_TRANSMITTING)], requests[:2])
    self.assertFalse(self.radar_transmitting)
    self._run(300)
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_relay_open_long_before_controls(self):
    # The car process restarted on the road with the radar transmitting. By the time controls start, the panda has seen
    # the radar's commands in the car's mode and lets nothing through. openpilot makes the requests all the same
    self._open_relay()
    self._before_controls(300)
    requests = self._radar_requests(self._run(RELAY_OPEN_CONTROL_FRAMES + 20))
    first = 300 + RELAY_OPEN_CONTROL_FRAMES
    self.assertEqual([(first, EXTENDED_SESSION), (first + 5, STOP_TRANSMITTING)], requests[:2])
    self.assertTrue(self.safety.get_relay_malfunction())
    self.assertTrue(self.radar_transmitting)

  def test_radar_transmitting_again(self):
    # The radar comes back on the road (it missed tester present, or restarted). openpilot stops sending in its place at
    # once. The panda sees the radar's gas and brake command where only openpilot's should be, treats it as a relay
    # fault and lets nothing more through, so it refuses the requests to silence the radar again too
    self._start()
    self._run(200)
    self.assertEqual([], self.refused)
    self.radar_transmitting, self.radar_in_session = True, False
    back = self.frame
    sent = self._run(100)
    self.assertEqual([], [frame for frame, _, _ in self._in_the_radars_place(sent) if frame > back])
    self.assertTrue(self.safety.get_relay_malfunction())
    self.assertEqual({EXTENDED_SESSION, STOP_TRANSMITTING}, {dat for _, dat in self._radar_requests(sent)})
    self.assertTrue(self.radar_transmitting)
    self.assertEqual(sent, self.refused)

  def test_fault_codes_cleared_at_start_up(self):
    sent = []
    self.CI.init(self.CP, self.CP_SP, lambda wait_for_one=False: [[]], lambda msgs: sent.extend(msgs))
    # openpilot asks the radar for its codes and then, answered or not, for a session to clear them. It doesn't ask the
    # radar to stop transmitting, and it sends nothing to any other module
    self.assertEqual({(RADAR_ADDR, READ_FAULT_CODES, 0), (RADAR_ADDR, EXTENDED_SESSION, 0)}, {tuple(msg) for msg in sent})

  def test_fault_codes_logged_before_they_are_cleared(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    with self.assertLogs(carlog, "WARNING") as logs:
      self.CI.init(self.CP, self.CP_SP, radar.can_recv, radar.can_send)
    self.assertEqual([READ_FAULT_CODES, GO_AHEAD, EXTENDED_SESSION, CLEAR_FAULT_CODES], radar.requests())
    self.assertEqual([LOST_COMMUNICATION_LOG, "clearing the radar's fault codes", "the radar's fault codes are cleared"],
                     fault_code_logs(logs))


class TestHondaCanfdLongStartUpEarlyTick(TestHondaCanfdLongStartUp):
  """The same start-ups with the panda's first tick right at the mode change: its check starts as early as it can"""
  PANDA_TICK_FRAME = 0


class TestHondaCanfdLongHandBack(CanfdLongCarTest):
  """
  The cruise handed back to the radar during a drive. The radar here transmits again a set time after the last
  request it heard, as a radar does whose diagnostic session has run out.
  """
  PT_ADDRS = (*CanfdLongCarTest.PT_ADDRS, 0x1A3)  # with the gear message of an automatic
  PARK, DRIVE = 1, 4

  def _setup(self, car):
    super()._setup(car)
    self.gear = self.DRIVE
    self.radar_returns_after = None  # frames after the last request it heard, or None if it never heard one
    self.radar_heard = 0
    self.radar_deaf = False
    self.radar_back = 0              # the frame of its first gas and brake command, or 0 if there is none yet
    self.radar_early = {}            # a message the radar sends again this many frames before that
    self.radar_first = {}            # the frame of the first of each

  def _radar_hears(self, request):
    if not self.radar_deaf:
      self.radar_heard = self.frame - 1
      super()._radar_hears(request)

  def _car_frames(self):
    silent_for = self.frame - self.radar_heard
    wait = None if self.radar_transmitting else self.radar_returns_after
    if wait is not None and silent_for >= wait:
      self.radar_transmitting, self.radar_in_session = True, False
    frames = super()._car_frames()
    if self.radar_transmitting and not self.radar_back and self.radar_last_frame == self.frame and self.radar_returns_after is not None:
      self.radar_back = self.frame

    make, pt = self.car_packer.make_can_msg, self.CAN.pt
    own = [make("GEARBOX_AUTO", pt, {"GEAR_SHIFTER": self.gear})]
    for name, before in self.radar_early.items():
      started = name in self.radar_first or (wait is not None and silent_for >= wait - before)
      if started and self.frame % 10 == 0:
        own.append(make(name, pt, {}))
        self.radar_first.setdefault(name, self.frame)
    for addr, dat, bus in own:
      self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
    return frames + own

  def _to_radar(self, sent):
    return [(frame, dat) for frame, addr, dat, _ in sent if addr == RADAR_ADDR]

  def _own(self, sent, *names):
    addrs = {self._addr(name) for name in names}
    return [frame for frame, addr, _, _ in sent if addr in addrs]

  def _state(self):
    return self.CI.get_radar_hand_back()

  def test_reports_the_radar_silenced_until_it_is_back(self):
    # from the first request that goes to the radar
    self._run(100)
    self.assertFalse(self.CI.get_radar_silenced())
    self._open_relay()
    sent = []
    while not self._to_radar(sent):
      self.assertFalse(self.CI.get_radar_silenced())
      sent = self._run(1)
    self.assertTrue(self.CI.get_radar_silenced())
    # through a hand-back, also one called off, up to the radar's first frame
    self._run(200)
    self.gear = self.PARK
    self._run(20)
    self.CI.set_radar_hand_back(True)
    self._run(100)
    self.CI.set_radar_hand_back(False)
    self._run(100)
    self.assertEqual("", self._state())
    self.radar_returns_after = 300
    self.CI.set_radar_hand_back(True)
    self._run(1)
    while not self.radar_back:
      self.assertEqual("waiting", self._state())
      self.assertTrue(self.CI.get_radar_silenced())
      self._run(1)
    self._run(1)
    self.assertEqual("returned", self._state())
    self.assertFalse(self.CI.get_radar_silenced())

  def test_reports_a_radar_that_goes_on_transmitting_as_not_silenced(self):
    # the radar hears none of the requests. It counts as silenced through three of them, and openpilot goes on asking
    # after that
    self.radar_deaf = True
    self._run(100)
    self._open_relay()
    sent = []
    while not self._to_radar(sent):
      sent = self._run(1)
    first = self.frame - 1
    for _ in range(3 * RadarStandIn.SILENCE_RETRY_FRAMES - 1):
      self.assertTrue(self.CI.get_radar_silenced())
      sent += self._run(1)
    self.assertTrue(self.CI.get_radar_silenced())
    sent += self._run(1)
    self.assertFalse(self.CI.get_radar_silenced())
    sent += self._run(200)
    self.assertFalse(self.CI.get_radar_silenced())
    self.assertTrue(self.radar_transmitting)
    every = RadarStandIn.SILENCE_RETRY_FRAMES
    self.assertEqual([(first + n * every + after, request) for n in range(8) for after, request in ((0, EXTENDED_SESSION), (5, STOP_TRANSMITTING))],
                     self._to_radar(sent)[:16])

  def test_reports_a_radar_back_on_the_road_as_not_silenced(self):
    # it transmits again by itself, and the panda lets no request through to it any more
    self._start()
    self._run(200)
    self.assertTrue(self.CI.get_radar_silenced())
    self.radar_transmitting, self.radar_in_session = True, False
    self._run(3 * RadarStandIn.SILENCE_RETRY_FRAMES + 10)
    self.assertTrue(self.radar_transmitting)
    self.assertFalse(self.CI.get_radar_silenced())
    self.assertEqual("", self._state())

  def test_reports_a_radar_found_silent(self):
    # openpilot started again while the radar was still silent. No request is sent to it, and it is kept silent
    self.radar_transmitting = False
    self._run(100)
    self._open_relay()
    sent = self._run(20)
    self.assertEqual({TESTER_PRESENT}, {dat for _, dat in self._to_radar(sent)})
    self.assertTrue(self.CI.get_radar_silenced())

  @staticmethod
  def _logged(logs):
    return [record.getMessage() for record in logs.records if record.getMessage().startswith("radar hand-back:")]

  def _parked_and_asked(self, returns_after):
    self._start()
    self._run(200)
    self.gear = self.PARK
    self._run(20)
    self.assertEqual("", self._state())
    self.radar_returns_after = returns_after
    self.CI.set_radar_hand_back(True)
    return self.frame

  def _assert_no_gap(self, sent, until=None):
    acc = self._own(sent, "ACC_CONTROL")
    self.assertEqual({2}, {b - a for a, b in zip(acc, acc[1:], strict=False)})
    if until is not None:
      self.assertTrue(1 <= until - acc[-1] <= 2)  # one normal period at most from openpilot's last to the radar's first
    return acc

  def _assert_handed_back(self, sent):
    back = self.radar_back
    self.assertGreater(back, 0)
    self.assertEqual("returned", self._state())
    self.assertTrue(self.safety.get_relay_malfunction())
    # nothing in the radar's place from its first frame on, and the panda lets nothing else through either
    self.assertEqual([], [frame for frame in self._own(sent, *ACC_MSGS, *DISPLAY_MSGS) if frame >= back])
    self.assertEqual([], [frame for frame, _ in self._to_radar(sent) if frame >= back])
    self.assertEqual([entry for entry in sent if entry[0] >= back], self.refused)

  def test_handed_back_when_the_radar_returns(self):
    for returns_after in (250, 500, 900):
      with self.subTest(returns_after=returns_after):
        self._setup(self.CAR)
        asked = self._parked_and_asked(returns_after)
        kept_silent = self.radar_heard
        with self.assertLogs(carlog, "WARNING") as logs:
          sent = self._run(returns_after + 150)

        # nothing goes to the radar from the step it was asked in, so it returns by its own timer
        self.assertEqual([], self._to_radar(sent))
        self.assertTrue(0 <= self.radar_back - kept_silent - returns_after <= 1)
        # openpilot's gas and brake command up to the radar's first, without a gap, and all let through
        acc = self._assert_no_gap(sent, until=self.radar_back)
        self.assertLessEqual(acc[0] - asked, 1)
        self._assert_handed_back(sent)
        self.assertEqual(["radar hand-back: the radar is left to return",
                          f"radar hand-back: the radar transmits again, {(self.radar_back - asked) / 100:.2f} s after it was left to return"],
                         self._logged(logs))

        # and it stays that way, whatever is asked from then on
        self.CI.set_radar_hand_back(False)
        self.gear = self.DRIVE
        later = self._run(300)
        self.radar_transmitting, self.radar_returns_after = False, None  # even if the radar were to pause
        later += self._run(300)
        self.assertEqual("returned", self._state())
        self.assertEqual([], self._to_radar(later) + self._own(later, *ACC_MSGS, *DISPLAY_MSGS))

  def test_waits_for_as_long_as_the_radar_takes(self):
    self._parked_and_asked(None)
    sent = self._run(3000)
    self.assertEqual("waiting", self._state())
    self.assertEqual([], self._to_radar(sent))
    self.assertEqual(1500, len(self._assert_no_gap(sent)))
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_only_when_asked_and_parked(self):
    engaged = structs.CarControl(enabled=True)
    steering = structs.CarControl(latActive=True)
    for asked, gear, CC in ((False, self.PARK, None), (True, self.DRIVE, None), (True, 2, None), (True, 3, None),
                            (True, self.PARK, engaged), (True, self.PARK, steering)):
      with self.subTest(asked=asked, gear=gear, CC=CC):
        self._setup(self.CAR)
        self._start()
        self.radar_returns_after = 250
        self.gear = gear
        self.CI.set_radar_hand_back(asked)
        sent = self._run(600, CC)
        self.assertEqual("", self._state())
        self.assertEqual([TESTER_PRESENT] * 60, [dat for _, dat in self._to_radar(sent)])
        self.assertFalse(self.radar_transmitting)

  def test_not_while_the_radar_still_transmits(self):
    # when a hand-back is asked for before the radar has been silenced, the radar is silenced first, as at any start
    self.gear = self.PARK
    self.CI.set_radar_hand_back(True)
    sent = self._run(100)
    self.assertEqual("", self._state())
    self._open_relay()
    sent = self._run(20)
    self.assertEqual([EXTENDED_SESSION, STOP_TRANSMITTING], [dat for _, dat in self._to_radar(sent)])
    self.assertFalse(self.radar_transmitting)

  def _assert_silenced_again(self, called_off, sent):
    to_radar = self._to_radar(sent)
    self.assertEqual([(called_off, EXTENDED_SESSION), (called_off + 5, STOP_TRANSMITTING)], to_radar[:2])
    self.assertEqual({TESTER_PRESENT}, {dat for _, dat in to_radar[2:]})
    self.assertEqual({10}, {b - a for (a, _), (b, _) in zip(to_radar[2:], to_radar[3:], strict=False)})
    self.assertEqual("", self._state())
    self.assertFalse(self.radar_transmitting)
    self.assertEqual([], self.refused)
    self.assertFalse(self.safety.get_relay_malfunction())

  def test_called_off_when_the_car_leaves_park(self):
    asked = self._parked_and_asked(500)
    first = len(self.sent)
    self._run(100)
    self.assertEqual("waiting", self._state())
    self.gear = self.DRIVE
    left = self.frame
    with self.assertLogs(carlog, "WARNING") as logs:
      self._run(600)
    # the radar is silenced again in the step the gear changed, without waiting to see it, and openpilot's commands never paused
    sent = self.sent[first:]
    self._assert_silenced_again(left, sent)
    self._assert_no_gap(sent)
    self.assertEqual([f"radar hand-back: called off after {(left - asked) / 100:.2f} s, the radar is silenced again"],
                     self._logged(logs))

    # back in Park the same request starts nothing. It has to be made again
    self.gear = self.PARK
    later = self._run(300)
    self.assertEqual("", self._state())
    self.assertEqual(30, len(self._to_radar(later)))
    self.CI.set_radar_hand_back(False)
    self._run(1)
    self.CI.set_radar_hand_back(True)
    self._run(1)
    self.assertEqual("waiting", self._state())

  def test_called_off_when_the_request_is_withdrawn(self):
    self._parked_and_asked(500)
    first = len(self.sent)
    self._run(100)
    self.CI.set_radar_hand_back(False)
    withdrawn = self.frame
    self._run(600)
    sent = self.sent[first:]
    self._assert_silenced_again(withdrawn, sent)
    self._assert_no_gap(sent)

    # asked again, it starts again
    self.CI.set_radar_hand_back(True)
    sent = self._run(700)
    self._assert_handed_back(sent)

  def test_radar_that_returns_after_it_was_called_off(self):
    # The radar misses the requests that should silence it again, or its first frame is quicker than they are. The panda
    # then lets nothing more through, and openpilot stops sending until it is restarted, as after a hand-back
    self._parked_and_asked(300)
    self._run(100)
    self.radar_deaf = True
    self.gear = self.DRIVE
    left = self.frame
    with self.assertLogs(carlog, "WARNING") as logs:
      sent = self._run(400)
    self.assertEqual(["radar hand-back: called off after 1.00 s, the radar is silenced again",
                      "radar hand-back: the radar transmits again, 2.90 s after it was left to return"], self._logged(logs))
    self.assertEqual([(left, EXTENDED_SESSION), (left + 5, STOP_TRANSMITTING)], self._to_radar(sent)[:2])
    self._assert_no_gap([entry for entry in sent if entry[0] < self.radar_back], until=self.radar_back)
    self._assert_handed_back(sent)

  def test_each_message_until_the_radars_own(self):
    # the radar sends two of its display messages again before its gas and brake command, and openpilot's stop with each
    self._parked_and_asked(500)
    self.radar_early = {"ACC_HUD": 60, "RADAR_HUD_CANFD": 30}
    sent = self._run(650)
    for name in self.radar_early:
      own = self._own(sent, name)
      self.assertGreater(len(own), 30)
      self.assertEqual([], [frame for frame in own if frame >= self.radar_first[name]])
      self.assertLess(self.radar_first[name], self.radar_back)
    self.assertEqual(self.radar_first["ACC_HUD"] + 30, self.radar_first["RADAR_HUD_CANFD"])
    # everything else goes on until the radar's gas and brake command
    self._assert_no_gap(sent, until=self.radar_back)
    for name in ("ACC_CONTROL_ON", "LANE_PATH", "HUD_OBJECTS"):
      self.assertTrue(1 <= self.radar_back - self._own(sent, name)[-1] <= 2)
    self._assert_handed_back(sent)

  def test_messages_resume_when_called_off(self):
    self._parked_and_asked(500)
    self.radar_early = {"ACC_HUD": 60}
    self._run(460)
    self.assertTrue("ACC_HUD" in self.radar_first)
    self.radar_early = {}
    self.gear = self.DRIVE
    sent = self._run(300)
    self.assertEqual(30, len(self._own(sent, "ACC_HUD")))
    self.assertEqual([], self.refused)


class TestHondaCanfdHandBackOtherwise(HondaCarTest):
  def test_nothing_with_the_cars_own_cruise(self):
    self.CI.set_radar_hand_back(True)
    sent = [msg for _ in range(300) for msg in self._step()[1]]
    self.assertEqual("", self.CI.get_radar_hand_back())
    self.assertFalse(self.CI.get_radar_silenced())
    self.assertEqual([], [msg for msg in sent if msg[0] == RADAR_ADDR])


class TestHondaCanfdLongStockCruise(HondaCarTest):
  PT_ADDRS = (0x1BE,)

  def test_radar_left_alone(self):
    # with the car's own cruise, openpilot sends nothing to the radar and nothing in its place, whatever is on the bus
    for car in sorted(HONDA_BOSCH_CANFD):
      self._setup(car)
      sent = []
      for _ in range(600):
        sent += self._step(structs.CarControl(enabled=True, longActive=True))[1]
      addrs = {addr for addr, _, _ in sent}
      names = {name for name in (*ACC_MSGS, *DISPLAY_MSGS) if self.car_packer.dbc.name_to_msg[name].address in addrs}
      self.assertEqual(set(), names, car)
      self.assertNotIn(RADAR_ADDR, addrs, car)
      self.assertIsNone(self.CI.CS.radar_watch, car)
      sent = []
      self.CI.init(self.CP, self.CP_SP, lambda wait_for_one=False: [[]], sent.extend)
      self.assertEqual([], sent, car)


class TestHondaCanfdStockCruiseFaultCodes(CanfdLongCarTest):
  """A start with the car's own cruise, the panda in its diagnostic mode: what a drive under openpilot left in the radar"""
  ALPHA_LONG = False

  def _setup(self, car):
    super()._setup(car)
    self.held = (0, 0)  # the first bit of two bytes of the radar's once-a-second message
    self.radar_flags = {}
    self.camera_flags = {}

  def _car_frames(self):
    make = self.car_packer.make_can_msg
    frames = super()._car_frames()
    if self.frame % 100 == 0:
      frames.append(make("BOSCH_SUPPLEMENTAL_CANFD", self.CAN.pt, {"SET_ME_X01": self.held[0], "SET_ME_X41": self.held[1]}))
    if self.frame % 10 == 0:
      frames.append(make("ACC_HUD", self.CAN.pt, self.radar_flags))
      frames.append(make("LKAS_HUD", self.CAN.camera, self.camera_flags))
    return frames

  def _start_up(self, radar):
    self._before_controls(150)
    with self.assertLogs(carlog, "WARNING") as logs:
      carlog.warning("start-up")
      self.CI.init(self.CP, self.CP_SP, radar.can_recv, radar.can_send)
    # the panda lets all of it through as it is
    self.assertTrue(all(self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)) for addr, dat, bus in radar.sent))
    return fault_code_logs(logs)

  def test_nothing_to_a_radar_that_reports_nothing(self):
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    self.assertEqual([], self._start_up(radar))
    self.assertEqual([], radar.sent)

  def test_codes_the_radar_holds_are_logged_and_cleared(self):
    for held in ((1, 1), (1, 0), (0, 1), (0x41, 0x41)):
      self._setup(self.CAR)
      self.held = held
      radar = DiagnosticRadar(LOST_COMMUNICATION)
      logs = self._start_up(radar)
      self.assertEqual([LOST_COMMUNICATION_LOG, "clearing the radar's fault codes", "the radar's fault codes are cleared"], logs)
      self.assertEqual([READ_FAULT_CODES, GO_AHEAD, EXTENDED_SESSION, CLEAR_FAULT_CODES], radar.requests())
      self.assertEqual({(RADAR_ADDR, self.CAN.pt)}, {(addr, bus) for addr, _, bus in radar.sent})
      self.assertEqual(b"", radar.stored)

  def test_other_bits_of_the_radars_message_are_not_the_sign(self):
    self.held = (0xFE, 0xFE)
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    self.assertEqual([], self._start_up(radar))
    self.assertEqual([], radar.sent)

  def test_a_problem_the_radar_or_the_camera_reports(self):
    for flags, name in (("radar_flags", "BRAKE_SYSTEM_ICON"), ("radar_flags", "ACC_PROBLEM"), ("radar_flags", "FCM_PROBLEM"),
                        ("camera_flags", "LKAS_PROBLEM"), ("camera_flags", "RDM_PROBLEM")):
      self._setup(self.CAR)
      setattr(self, flags, {name: 1})
      radar = DiagnosticRadar(b"\x51\x23\x4b\x2f")
      logs = self._start_up(radar)
      self.assertEqual(["the radar's fault codes: C1123-4B/2F", "clearing the radar's fault codes", "the radar's fault codes are cleared"],
                       logs, name)
      self.assertEqual([READ_FAULT_CODES, EXTENDED_SESSION, CLEAR_FAULT_CODES], radar.requests(), name)

  def test_left_while_the_car_is_moving(self):
    self.held = (1, 1)
    self.speed = 0.5
    radar = DiagnosticRadar(LOST_COMMUNICATION)
    self.assertEqual(["the radar's fault codes are left: the car is moving"], self._start_up(radar))
    self.assertEqual([], radar.sent)

  def test_left_when_the_radar_gives_no_answer(self):
    self.held = (1, 1)
    radar = DiagnosticRadar(LOST_COMMUNICATION, unanswered=(0x19,))
    self.assertEqual(["the radar's fault codes were not read"], self._start_up(radar))
    self.assertEqual([READ_FAULT_CODES], radar.requests())
    self.assertEqual(LOST_COMMUNICATION, radar.stored)

  def test_every_canfd_honda(self):
    for car in sorted(HONDA_BOSCH_CANFD):
      self._setup(car)
      self.held = (1, 1)
      radar = DiagnosticRadar(LOST_COMMUNICATION)
      self._start_up(radar)
      self.assertEqual(b"", radar.stored, car)


class TestHondaCanfdLongMessages(CanfdLongCarTest):
  def setUp(self):
    super().setUp()
    self._start()

  def test_each_at_the_radars_rate(self):
    sent = self._run(200)
    for name, rate in ACC_MSGS.items():
      self.assertEqual(2 * rate, len(self._decoded(sent, name, self.CAN.pt)), name)
      self.assertEqual([], self._decoded(sent, name, self.CAN.camera), name)
    for name, rate in DISPLAY_MSGS.items():
      to_car, to_camera = self._decoded(sent, name, self.CAN.pt), self._decoded(sent, name, self.CAN.camera)
      self.assertEqual(2 * rate, len(to_car), name)
      self.assertEqual(to_car, to_camera, name)  # the camera gets the same frame, counter and all
    self.assertEqual([], self.refused)

  def test_each_at_the_radars_time(self):
    # the radar sends each message at a set time after a reference message that keeps coming while it is silent;
    # openpilot's are sent one frame before that
    sent = self._run(200)
    for name, period, after in (("RADAR_LEAD", 20, 11), ("RADAR_LEAD2", 20, 11), ("RADAR_HUD_CANFD", 10, 9), ("ACC_HUD", 10, 9),
                                ("BOSCH_SUPPLEMENTAL_CANFD", 100, 99), ("LANE_PATH", 2, 1), ("HUD_OBJECTS", 2, 1)):
      self.assertEqual({after}, {msg["frame"] % period for msg in self._decoded(sent, name, self.CAN.pt)}, name)

  def test_lane_and_cars_take_turns_through_the_slots(self):
    sent = self._run(200)
    lane = [msg["MUX"] for msg in self._decoded(sent, "LANE_PATH", self.CAN.pt)]
    start = MUX_SEQUENCE.index(lane[0])
    self.assertEqual([MUX_SEQUENCE[(start + i) % 40] for i in range(100)], lane)
    self.assertEqual(lane, [msg["MUX"] for msg in self._decoded(sent, "HUD_OBJECTS", self.CAN.pt)])

  def test_radar_lead_repeats_the_reference_counter(self):
    # the car's reference message counts 0-3. The frame before each RADAR_LEAD is its last one
    leads = self._decoded(self._run(200), "RADAR_LEAD", self.CAN.pt)
    counters = [msg["CNTR_REF"] for msg in leads]
    self.assertEqual([(counters[0] + i) % 4 for i in range(10)], counters)
    for msg in leads:
      self.assertEqual((1, 140), (msg["SET_ME_X01"], msg["TARGET_SPEED_MAYBE"]))

  def test_fixed_content(self):
    sent = self._run(200)
    for msg in self._decoded(sent, "RADAR_LEAD2", self.CAN.pt):
      self.assertEqual((0x88, 0x78, 0), (msg["SET_ME_X88"], msg["SET_ME_X78"], msg["LEAD_DISTANCE_MAYBE"]))
    for msg in self._decoded(sent, "BOSCH_SUPPLEMENTAL_CANFD", self.CAN.pt):
      self.assertEqual((0x00, 0x00), (msg["SET_ME_X01"], msg["SET_ME_X41"]))
    for msg in self._decoded(sent, "ACC_CONTROL_ON", self.CAN.pt):
      self.assertEqual(0, msg["CONTROL_ON"])

  def test_no_lane_and_no_cars_without_a_model(self):
    sent = self._run(200)
    for msg in self._decoded(sent, "LANE_PATH", self.CAN.pt):
      first = ((msg["MUX"] - 1) % 16) * 4
      expected = [0 if first + i < IDLE_POINTS else NO_POINT for i in range(4)]
      self.assertEqual(expected, [msg[f"PATH_OFFSET_{i + 1}"] for i in range(4)])
    for msg in self._decoded(sent, "HUD_OBJECTS", self.CAN.pt):
      self.assertEqual((0, 0, -1, -128), (msg["OBJECT_ID"], msg["IS_LEAD_CAR"], msg["CAR_TYPE"], msg["ROTATION"]))
      self.assertAlmostEqual(196.9, msg["LONG_DIST"], places=1)
      self.assertAlmostEqual(204.7, msg["LAT_DIST"], places=1)
    for msg in self._decoded(sent, "RADAR_LEAD", self.CAN.pt):
      self.assertEqual((IDLE_POINTS, 0, 0), (msg["LANE_PATH_LENGTH"], msg["LEFT_LANE"], msg["RIGHT_LANE"]))

  def test_lane_and_cars_from_the_model(self):
    self.speed = 20.0
    self.model = model_msg(left=-1.25, right=2.25, leads=[(30.0, -1.0, 20.0, 0.9), (60.0, 0.0, 20.0, 0.9), (30.0, -1.0, 20.0, 0.9)])
    self._run(100)
    sent = self._run(200)

    # the 40 points of the lane, 4 per frame
    points = {}
    for msg in self._decoded(sent, "LANE_PATH", self.CAN.pt):
      first = ((msg["MUX"] - 1) % 16) * 4
      points.update({first + i: msg[f"PATH_OFFSET_{i + 1}"] for i in range(4)})
    length = MAX_POINTS
    expected = [float(v) for v in np.round(-GAIN[:length] * 0.5)] + [NO_POINT] * (POINTS - length)
    self.assertEqual(expected, [points[i] for i in range(POINTS)])
    for msg in self._decoded(sent, "RADAR_LEAD", self.CAN.pt):
      self.assertEqual((length, 3, 3), (msg["LANE_PATH_LENGTH"], msg["LEFT_LANE"], msg["RIGHT_LANE"]))

    # the lead in slot 0 and the car beyond it in slot 1. The third prediction is the lead again
    slots = {}
    for msg in self._decoded(sent, "HUD_OBJECTS", self.CAN.pt):
      slots.setdefault((msg["MUX"] - 1) % 16, []).append(msg)
    self.assertEqual(set(range(10)), set(slots))
    for msg in slots[0]:
      self.assertEqual((1, 1, CAR_OBJECT, -1), (msg["OBJECT_ID"], msg["IS_LEAD_CAR"], msg["CAR_TYPE"], msg["ROTATION"]))
      self.assertAlmostEqual(30.0, msg["LONG_DIST"], delta=0.2)
      self.assertAlmostEqual(lateral_scale(30.0) * 1.0, msg["LAT_DIST"], delta=0.1)
    for msg in slots[1]:
      self.assertEqual((2, 0, CAR_OBJECT, 0), (msg["OBJECT_ID"], msg["IS_LEAD_CAR"], msg["CAR_TYPE"], msg["ROTATION"]))
      self.assertAlmostEqual(60.0, msg["LONG_DIST"], delta=0.2)
    for slot in range(2, 10):
      self.assertEqual({0}, {msg["OBJECT_ID"] for msg in slots[slot]}, slot)
    self.assertEqual([], self.refused)

  def test_model_values_that_are_not_numbers_draw_nothing(self):
    self.speed = 20.0
    self.model = model_msg(leads=[(30.0, -1.0, 20.0, 0.9)])
    self._run(100)
    # a lane line and the lead at a good probability, each with a value that is not a number
    self.model = model_msg(leads=[(math.nan, -1.0, 20.0, 0.9)])
    self.model.laneLines[1].y[3] = math.nan
    self._run(100)
    sent = self._run(200)
    for msg in self._decoded(sent, "RADAR_LEAD", self.CAN.pt):
      self.assertEqual((IDLE_POINTS, 0, 0), (msg["LANE_PATH_LENGTH"], msg["LEFT_LANE"], msg["RIGHT_LANE"]))
    self.assertEqual({0}, {msg["OBJECT_ID"] for msg in self._decoded(sent, "HUD_OBJECTS", self.CAN.pt)})
    # and everything else goes on
    for name, rate in ACC_MSGS.items():
      self.assertEqual(2 * rate, len(self._decoded(sent, name, self.CAN.pt)), name)
    self.assertEqual([], self.refused)


class TestHondaCanfdLongGasBrake(CanfdLongCarTest):
  def setUp(self):
    super().setUp()
    self._start()

  def _acc(self, frames, CC=None):
    sent = self._run(frames, CC)
    return self._decoded(sent, "ACC_CONTROL", self.CAN.pt), sent

  def test_not_engaged(self):
    acc, sent = self._acc(100)
    for msg in acc:
      self.assertEqual((0, -30000, 0.0, 0, 0, 0), (msg["CONTROL_ON"], msg["GAS_COMMAND"], msg["ACCEL_COMMAND"], msg["BRAKE_REQUEST"],
                                                   msg["STANDSTILL"], msg["STANDSTILL_RELEASE"]))
      self.assertEqual((0, 0, 0), (msg["AEB_STATUS"], msg["AEB_PREPARE"], msg["AEB_BRAKING"]))
    for msg in self._decoded(sent, "RADAR_HUD_CANFD", self.CAN.pt):
      self.assertEqual((0, 0, 1, 1), (msg["ACC_ON"], msg["CMBS_ENABLED_MAYBE"], msg["SET_ME_X01"], msg["SET_ME_X01_2"]))
    for msg in self._decoded(sent, "ACC_HUD", self.CAN.pt):
      self.assertEqual((0, 255, 0, 0), (msg["ACC_ON"], msg["CRUISE_SPEED"], msg["SET_ME_X01"], msg["SET_ME_X01_2"]))

  def test_gas(self):
    self._engage()
    acc, _ = self._acc(100, self._long(1.0, LongCtrlState.off))
    # 1 m/s^2 is half of this car's table, which ends at 2000
    self.assertEqual([float(min(GAS_STEP_MAX * (i + 1), 1000)) for i in range(50)], [msg["GAS_COMMAND"] for msg in acc])
    for msg in acc:
      self.assertEqual((5, 1.0, 0, 0, 1), (msg["CONTROL_ON"], msg["ACCEL_COMMAND"], msg["BRAKE_REQUEST"], msg["STANDSTILL"], msg["STANDSTILL_RELEASE"]))
    self.assertEqual([], self.refused)

  def test_brake(self):
    self._engage()
    acc, _ = self._acc(100, self._long(-1.5, LongCtrlState.off))
    for msg in acc:
      self.assertEqual((5, -30000, -1.5, 1), (msg["CONTROL_ON"], msg["GAS_COMMAND"], msg["ACCEL_COMMAND"], msg["BRAKE_REQUEST"]))
    self.assertEqual([], self.refused)

  def test_gas_and_brake_go_by_the_pedal_force(self):
    # holding speed uphill takes gas at zero acceleration, and a little braking downhill
    self._engage()
    self.speed = 20.0
    for pitch, gas, brake in ((0.05, True, 0), (-0.05, False, 1)):
      CC = self._long(0.0, LongCtrlState.off)
      CC.orientationNED = [0.0, pitch, 0.0]
      acc, _ = self._acc(100, CC)
      self.assertEqual((gas, brake, 0.0), (acc[-1]["GAS_COMMAND"] > 0, acc[-1]["BRAKE_REQUEST"], acc[-1]["ACCEL_COMMAND"]))
    self.assertEqual([], self.refused)

  def test_stopping_and_starting(self):
    self._engage()
    acc, _ = self._acc(100, self._long(-1.0, LongCtrlState.stopping))
    self.assertEqual({(1, 0)}, {(msg["STANDSTILL"], msg["STANDSTILL_RELEASE"]) for msg in acc})
    self.assertTrue(np.allclose([-0.002 * (i + 1) for i in range(50)], [msg["ACCEL_COMMAND"] for msg in acc], atol=0.006))
    acc, _ = self._acc(100, self._long(1.0, LongCtrlState.starting))
    self.assertEqual({(0, 1)}, {(msg["STANDSTILL"], msg["STANDSTILL_RELEASE"]) for msg in acc})
    self.assertEqual([], self.refused)

  def test_reported_back(self):
    self._engage()
    self._run(10, self._long(-1.5, LongCtrlState.off))
    actuators, _ = self.CI.apply(self._long(-1.5, LongCtrlState.off).as_reader(), structs.CarControlSP(), 0)
    self.assertAlmostEqual(-1.5, actuators.accel)
    # the learned values, where nothing else is reported on this car
    self.assertEqual((0.0, 1.0, 1.0), (actuators.speed, actuators.gas, actuators.brake))
    for _ in range(2):  # the gas and brake step is every second frame
      actuators, _ = self.CI.apply(structs.CarControl().as_reader(), structs.CarControlSP(), 0)
    self.assertEqual(0.0, actuators.accel)

  def test_dash_shows_engaged_and_the_set_speed(self):
    self._engage()
    CC = self._long(0.0, LongCtrlState.off)
    CC.hudControl.setSpeed = 30.0
    sent = self._run(400, CC)
    hud = self._decoded(sent, "RADAR_HUD_CANFD", self.CAN.pt)
    self.assertEqual({1}, {msg["ACC_ON"] for msg in hud})
    # raised for 3 s after engaging, as the radar does
    self.assertEqual([1] * 30 + [0] * 10, [msg["CMBS_ENABLED_MAYBE"] for msg in hud])
    for msg in self._decoded(sent, "ACC_HUD", self.CAN.pt):
      self.assertEqual((1, 1, 1), (msg["ACC_ON"], msg["SET_ME_X01"], msg["SET_ME_X01_2"]))
      self.assertNotEqual(255, msg["CRUISE_SPEED"])
    self.assertEqual({5}, {msg["CONTROL_ON"] for msg in self._decoded(sent, "ACC_CONTROL", self.CAN.pt)})
    self.assertEqual([], self.refused)

  def test_dash_shows_the_set_speed_while_there_is_one(self):
    # engaged or not. openpilot reports 255 km/h while it has none, and nothing before its first message
    for enabled in (False, True):
      CC = structs.CarControl(enabled=enabled)
      for set_speed, shown in [(0.0, False), (30.0, True), (255.0 / 3.6, False), (float(np.float32(255.0 / 3.6)), False), (40.0, True)]:
        CC.hudControl.setSpeed = set_speed
        speeds = {msg["CRUISE_SPEED"] for msg in self._decoded(self._run(50, CC), "ACC_HUD", self.CAN.pt)}
        self.assertEqual(1, len(speeds))
        self.assertEqual(shown, speeds != {255}, (enabled, set_speed))


class TestHondaCanfdLongEveryCar(CanfdLongCarTest):
  """The other CAN FD Hondas go through the same start-up and send the same commands as the 2026 Pilot"""

  def test_start_up_gas_and_brake(self):
    for car in sorted(HONDA_BOSCH_CANFD - {self.CAR}):
      self._setup(car)
      self._start()
      self._engage()
      # at full acceleration the gas command climbs to the top of this car's range, and the panda lets it through
      sent = self._run(100, self._long(2.0, LongCtrlState.off))
      acc = self._decoded(sent, "ACC_CONTROL", self.CAN.pt)
      self.assertEqual(50, len(acc), car)
      supplemental = self._decoded(sent, "BOSCH_SUPPLEMENTAL_CANFD", self.CAN.pt)
      self.assertEqual([(0x01, 0x41)], [(msg["SET_ME_X01"], msg["SET_ME_X41"]) for msg in supplemental], car)
      gas_max = float(self.CI.CC.params.BOSCH_GAS_LOOKUP_V[1])
      self.assertEqual((gas_max, 2.0, 0), (acc[-1]["GAS_COMMAND"], acc[-1]["ACCEL_COMMAND"], acc[-1]["BRAKE_REQUEST"]), car)
      acc = self._decoded(self._run(100, self._long(-3.5, LongCtrlState.off)), "ACC_CONTROL", self.CAN.pt)
      self.assertEqual((-30000, -3.5, 1), (acc[-1]["GAS_COMMAND"], acc[-1]["ACCEL_COMMAND"], acc[-1]["BRAKE_REQUEST"]), car)
      self.assertEqual([], self.refused, car)


class TestHondaCanfdLongCarState(CanfdLongCarTest):
  def _state(self, frames, CC=None):
    self._run(frames, CC)
    return self.CI.CS.out

  def test_speed_held_through_the_end_of_a_stop(self):
    # the car's speed signal snaps to zero shortly before the car has stopped. While openpilot is braking, the speed
    # carries on from the last one at the planned deceleration
    self._start()
    braking = self._long(-0.5)
    self.speed = 0.3
    self.assertFalse(self._state(50, braking).standstill)
    self.speed = 0.0
    out = self._state(1, braking)
    self.assertFalse(out.standstill)
    self.assertAlmostEqual(0.3, out.vEgo, delta=0.03)
    self.assertEqual(0.0, out.vEgoRaw)  # the signal as it is
    out = self._state(57, braking)
    self.assertFalse(out.standstill)
    self.assertLess(out.vEgo, 0.1)
    self.assertTrue(self._state(3, braking).standstill)  # 0.3 m/s at 0.5 m/s^2: stopped after 0.6 s
    out = self._state(100, braking)
    self.assertTrue(out.standstill)
    self.assertAlmostEqual(0.0, out.vEgo, delta=0.01)

  def test_speed_not_held_otherwise(self):
    self._start()
    for CC in (None, self._long(0.5)):  # not controlling the speed, or accelerating
      self.speed = 0.3
      self.assertFalse(self._state(50, CC).standstill)
      self.speed = 0.0
      out = self._state(1, CC)
      self.assertTrue(out.standstill)
      self.assertEqual(0.0, out.vEgoRaw)

  def test_cruise_fault(self):
    self._start()
    self.assertFalse(self._state(STARTUP_FAULT_FRAMES, None).accFaulted)
    self.assertTrue(self.CI.CS.out.cruiseState.available)
    self.cruise_fault = 1
    out = self._state(2, None)
    self.assertTrue(out.accFaulted)
    self.assertTrue(out.cruiseState.available)

  def test_cruise_fault_left_over_at_start_up(self):
    # the brake module can start a drive with a fault from the last one and drop it by itself. During the start-up time
    # cruise shows as not available, and no fault is reported
    self.cruise_fault = 1
    out = self._state(300, None)
    self.assertEqual((False, False), (out.accFaulted, out.cruiseState.available))
    self.cruise_fault = 0
    out = self._state(2, None)
    self.assertEqual((False, True), (out.accFaulted, out.cruiseState.available))
    # one that comes back during the start-up time is still taken as left over
    self.cruise_fault = 1
    out = self._state(100, None)
    self.assertEqual((False, False), (out.accFaulted, out.cruiseState.available))
    # after it a fault is a fault
    self.cruise_fault = 0
    self._state(STARTUP_FAULT_FRAMES, None)
    self.cruise_fault = 1
    out = self._state(2, None)
    self.assertEqual((True, True), (out.accFaulted, out.cruiseState.available))

  def test_cruise_fault_that_stays_is_reported(self):
    # a fault that is there from the start and doesn't go away is hidden for the start-up time and no longer
    self.cruise_fault = 1
    out = self._state(STARTUP_FAULT_FRAMES, None)
    self.assertEqual((False, False), (out.accFaulted, out.cruiseState.available))
    out = self._state(1, None)
    self.assertEqual((True, True), (out.accFaulted, out.cruiseState.available))
    out = self._state(500, None)
    self.assertEqual((True, True), (out.accFaulted, out.cruiseState.available))


if __name__ == "__main__":
  unittest.main()
