#!/usr/bin/env python3
import unittest
import numpy as np
from collections.abc import Callable

from opendbc.car.honda.values import HondaSafetyFlags
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.common as common
from opendbc.car.structs import CarParams
from opendbc.safety.tests.gas_interceptor_common import GasInterceptorSafetyTest

from opendbc.sunnypilot.car.honda.values_ext import HondaSafetyFlagsSP

HONDA_N_COMMON_TX_MSGS = [[0xE4, 0], [0x194, 0], [0x1FA, 0], [0x30C, 0], [0x33D, 0]]
class Btn:
  NONE = 0
  MAIN = 1
  CANCEL = 2
  SET = 3
  RESUME = 4

# Honda safety has several different configurations tested here:
#  * Nidec
#    * normal (PCM-enable)
#    * alt SCM messages  (PCM-enable)
#    * gas interceptor (button-enable)
#    * gas interceptor with alt SCM messages (button-enable)
#  * Bosch
#    * Bosch with Longitudinal Support
#  * Bosch Radarless
#    * Bosch Radarless with Longitudinal Support
class HondaButtonEnableBase(common.CarSafetyTest):
  _acc_state_msg: Callable[..., libsafety_py.CANPacket]
  _button_msg: Callable[..., libsafety_py.CANPacket]

  # override these inherited tests since we're using button enable
  def test_disable_control_allowed_from_cruise(self):
    pass

  def test_enable_control_allowed_from_cruise(self):
    pass

  def test_cruise_engaged_prev(self):
    pass

  def test_buttons_with_main_off(self):
    for btn in (Btn.SET, Btn.RESUME, Btn.CANCEL):
      self.safety.set_controls_allowed(1)
      self._rx(self._acc_state_msg(False))
      self._rx(self._button_msg(btn, main_on=False))
      self.assertFalse(self.safety.get_controls_allowed())

  def test_set_resume_buttons(self):
    """
      Both SET and RES should enter controls allowed on their falling edge.
    """
    for main_on in (True, False):
      self._rx(self._acc_state_msg(main_on))
      for btn_prev in range(8):
        for btn_cur in range(8):
          self._rx(self._button_msg(Btn.NONE))
          self.safety.set_controls_allowed(0)
          for _ in range(10):
            self._rx(self._button_msg(btn_prev))
            self.assertFalse(self.safety.get_controls_allowed())

          # should enter controls allowed on falling edge and not transitioning to cancel or main
          should_enable = (main_on and
                           btn_cur != btn_prev and
                           btn_prev in (Btn.RESUME, Btn.SET) and
                           btn_cur not in (Btn.CANCEL, Btn.MAIN))

          self._rx(self._button_msg(btn_cur, main_on=main_on))
          self.assertEqual(should_enable, self.safety.get_controls_allowed(), msg=f"{main_on=} {btn_prev=} {btn_cur=}")

  def test_main_cancel_buttons(self):
    """
      Both MAIN and CANCEL should exit controls immediately.
    """
    for btn in (Btn.MAIN, Btn.CANCEL):
      self.safety.set_controls_allowed(1)
      self._rx(self._button_msg(btn, main_on=True))
      self.assertFalse(self.safety.get_controls_allowed())


class HondaPcmEnableBase(common.CarSafetyTest):
  _acc_state_msg: Callable[..., libsafety_py.CANPacket]
  _button_msg: Callable[..., libsafety_py.CANPacket]

  def test_buttons(self):
    """
      Buttons should only cancel in this configuration,
      since our state is tied to the PCM's cruise state.
    """
    for controls_allowed in (True, False):
      for main_on in (True, False):
        # not a valid state
        if controls_allowed and not main_on:
          continue

        for btn in (Btn.SET, Btn.RESUME, Btn.CANCEL):
          self.safety.set_controls_allowed(controls_allowed)
          self._rx(self._acc_state_msg(main_on))

          # btn + none for falling edge
          self._rx(self._button_msg(btn, main_on=main_on))
          self._rx(self._button_msg(Btn.NONE, main_on=main_on))

          if btn == Btn.CANCEL:
            self.assertFalse(self.safety.get_controls_allowed())
          else:
            self.assertEqual(controls_allowed, self.safety.get_controls_allowed())
class HondaBase(common.CarSafetyTest):
  MAX_BRAKE = 255
  PT_BUS: int  # must be set when inherited
  STEER_BUS: int  # must be set when inherited
  BUTTONS_BUS: int  # must be set when inherited, tx on this bus, rx on PT_BUS

  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194)}  # STEERING_CONTROL

  cnt_speed = 0
  cnt_button = 0
  cnt_brake = 0
  cnt_powertrain_data = 0
  cnt_acc_state = 0

  def _powertrain_data_msg(self, cruise_on=None, brake_pressed=None, gas_pressed=None):
    # preserve the state
    if cruise_on is None:
      # or'd with controls allowed since the tests use it to "enable" cruise
      cruise_on = self.safety.get_cruise_engaged_prev() or self.safety.get_controls_allowed()
    if brake_pressed is None:
      brake_pressed = self.safety.get_brake_pressed_prev()
    if gas_pressed is None:
      gas_pressed = self.safety.get_gas_pressed_prev()

    values = {
      "ACC_STATUS": cruise_on,
      "BRAKE_PRESSED": brake_pressed,
      "PEDAL_GAS": gas_pressed,
    }
    return self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, values)

  def _pcm_status_msg(self, enable):
    return self._powertrain_data_msg(cruise_on=enable)

  def _speed_msg(self, speed):
    values = {"XMISSION_SPEED": speed}
    return self.packer.make_can_msg_safety("ENGINE_DATA", self.PT_BUS, values)

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_FEEDBACK", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)

  def _user_brake_msg(self, brake):
    return self._powertrain_data_msg(brake_pressed=brake)

  def _user_gas_msg(self, gas):
    return self._powertrain_data_msg(gas_pressed=gas)

  def _lateral_steer_msg(self):
    return self._send_steer_msg(1)

  def _send_steer_msg(self, steer):
    values = {"STEER_TORQUE": steer}
    return self.packer.make_can_msg_safety("STEERING_CONTROL", self.STEER_BUS, values)

  def test_disengage_on_main(self):
    self.safety.set_controls_allowed(1)
    self._rx(self._acc_state_msg(True))
    self.assertTrue(self.safety.get_controls_allowed())
    self._rx(self._acc_state_msg(False))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_steer_safety_check(self):
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      self.assertTrue(self._tx(self._send_steer_msg(0x0000)))
      self.assertEqual(controls_allowed, self._tx(self._send_steer_msg(0x1000)))
      self.assertEqual(controls_allowed, self._tx(self._send_steer_msg(1)))

  def test_vehicle_moving(self):
    # XMISSION_SPEED is 0.01 kph per bit: 0.01 sets only the low byte, 2.56 only the high byte
    for speed in (0.01, 2.56):
      # a brake press that was already pressed only disengages while moving
      self._rx(self._speed_msg(0))
      self._rx(self._user_brake_msg(1))
      self.safety.set_controls_allowed(1)
      self._rx(self._speed_msg(speed))
      self._rx(self._user_brake_msg(1))
      self.assertFalse(self.safety.get_controls_allowed())

  def _lkas_button_msg(self, lkas_button=False, setting_btn=0):
    values = {"CRUISE_SETTING": 1 if lkas_button else setting_btn, "COUNTER": self.cnt_button % 4}
    self.__class__.cnt_button += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def test_enable_control_allowed_with_mads_button(self):
    """Tests MADS button state transitions and internal button press state."""
    for enable_mads in (True, False):
      with self.subTest("enable_mads", mads_enabled=enable_mads):
        self.safety.set_mads_params(enable_mads, False, False)

        # Verify initial state
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())  # NOT_PRESSED
        self.assertFalse(self.safety.get_controls_allowed_lateral())

        # Verify press sets correct internal state
        self._rx(self._lkas_button_msg(False, 1))
        self.assertEqual(1, self.safety.get_mads_button_press())  # PRESSED
        self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Verify release sets correct internal state
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())  # NOT_PRESSED
        self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Test invalid values - should not change button press state
        for invalid_setting in (2, 3):
          self._rx(self._lkas_button_msg(False, invalid_setting))
          self.assertEqual(0, self.safety.get_mads_button_press())  # Should remain NOT_PRESSED
          self.assertEqual(enable_mads, self.safety.get_controls_allowed_lateral())

        # Verify we can still transition after invalid values
        self._rx(self._lkas_button_msg(False, 1))
        self.assertEqual(1, self.safety.get_mads_button_press())
        self._rx(self._lkas_button_msg(False, 0))
        self.assertEqual(0, self.safety.get_mads_button_press())
# ********************* Honda Nidec **********************
class TestHondaNidecSafetyBase(HondaBase):
  DBC = "honda_civic_touring_2016_can_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hondaNidec

  TX_MSGS = HONDA_N_COMMON_TX_MSGS
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x33D, 0x30C]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194, 0x33D, 0x30C)}

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  MAX_GAS = 198

  BRAKE_SIG = "COMPUTER_BRAKE"

  def _send_brake_msg(self, brake, aeb_req=0, bus=0):
    values = {self.BRAKE_SIG: brake, "AEB_REQ_1": aeb_req}
    return self.packer.make_can_msg_safety("BRAKE_COMMAND", bus, values)

  def _rx_brake_msg(self, brake, aeb_req=0):
    return self._send_brake_msg(brake, aeb_req, bus=2)

  def _send_acc_hud_msg(self, pcm_gas, pcm_speed):
    # Used to control ACC on Nidec without pedal
    values = {"PCM_GAS": pcm_gas, "PCM_SPEED": pcm_speed}
    return self.packer.make_can_msg_safety("ACC_HUD", 0, values)

  def test_alt_steer_safety_check(self):
    # CR-V and RDX steer with 0x194
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(common.make_msg(0, 0x194, dat=b'\x10\x00\x00\x00')))

  def test_brake_switch_debounce(self):
    # brake switch alone counts as brake pressed once set for two frames
    self._rx(self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, {"BRAKE_SWITCH": 1}))
    self.assertFalse(self.safety.get_brake_pressed_prev())
    self._rx(self.packer.make_can_msg_safety("POWERTRAIN_DATA", self.PT_BUS, {"BRAKE_SWITCH": 1}))
    self.assertTrue(self.safety.get_brake_pressed_prev())

  def test_acc_hud_safety_check(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for pcm_gas in range(255):
        for pcm_speed in range(100):
          send = (controls_allowed and pcm_gas <= self.MAX_GAS) or (pcm_gas == 0 and pcm_speed == 0)
          self.assertEqual(send, self._tx(self._send_acc_hud_msg(pcm_gas, pcm_speed)))

  def test_fwd_hook(self):
    # normal operation, not forwarding AEB
    self.FWD_BLACKLISTED_ADDRS[2].append(0x1FA)
    self.safety.set_honda_fwd_brake(False)
    super().test_fwd_hook()

    # forwarding AEB brake signal
    self.FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x33D, 0x30C]}
    self.safety.set_honda_fwd_brake(True)
    super().test_fwd_hook()

  def test_honda_fwd_brake_latching(self):
    # Shouldn't fwd stock Honda requesting brake without AEB
    self.assertTrue(self._rx(self._rx_brake_msg(self.MAX_BRAKE, aeb_req=0)))
    self.assertFalse(self.safety.get_honda_fwd_brake())

    # Now allow controls and request some brake
    openpilot_brake = round(self.MAX_BRAKE / 2.0)
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._send_brake_msg(openpilot_brake)))

    # Still shouldn't fwd stock Honda brake until it's more than openpilot's
    for stock_honda_brake in range(self.MAX_BRAKE + 1):
      self.assertTrue(self._rx(self._rx_brake_msg(stock_honda_brake, aeb_req=1)))
      should_fwd_brake = stock_honda_brake >= openpilot_brake
      self.assertEqual(should_fwd_brake, self.safety.get_honda_fwd_brake())

    # Shouldn't stop fwding until AEB event is over
    for stock_honda_brake in range(self.MAX_BRAKE + 1)[::-1]:
      self.assertTrue(self._rx(self._rx_brake_msg(stock_honda_brake, aeb_req=1)))
      self.assertTrue(self.safety.get_honda_fwd_brake())

    self.assertTrue(self._rx(self._rx_brake_msg(0, aeb_req=0)))
    self.assertFalse(self.safety.get_honda_fwd_brake())

  def test_brake_safety_check(self):
    for fwd_brake in [False, True]:
      self.safety.set_honda_fwd_brake(fwd_brake)
      for brake in np.arange(0, self.MAX_BRAKE + 10, 1):
        for controls_allowed in [True, False]:
          self.safety.set_controls_allowed(controls_allowed)
          if fwd_brake:
            send = False  # block openpilot brake msg when fwd'ing stock msg
          elif controls_allowed:
            send = self.MAX_BRAKE >= brake >= 0
          else:
            send = brake == 0
          self.assertEqual(send, self._tx(self._send_brake_msg(brake)))

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_REQ_1": 1}, {"AEB_REQ_2": 1}, {"AEB_STATUS": 1}):
        values = {"COMPUTER_BRAKE": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("BRAKE_COMMAND", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._send_brake_msg(0)))
class TestHondaNidecPcmSafety(HondaPcmEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode
  """

  # Nidec doesn't disengage on falling edge of cruise. See comment in safety_honda.h
  def test_disable_control_allowed_from_cruise(self):
    pass
class TestHondaNidecGasInterceptorSafety(GasInterceptorSafetyTest, HondaButtonEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode with a gas interceptor, switches to a button-enable car
  """

  TX_MSGS = HONDA_N_COMMON_TX_MSGS + [[0x200, 0]]
  INTERCEPTOR_THRESHOLD = 492
  GAS_PRESSED_THRESHOLD = 492

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.GAS_INTERCEPTOR
    super().setUp()
class TestHondaNidecPcmAltSafety(TestHondaNidecPcmSafety):
  """
    Covers the Honda Nidec safety mode with alt SCM messages
  """
  DBC = "acura_ilx_2016_can_generated"

  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons, "MAIN_ON": main_on}
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)
class TestHondaNidecAltGasInterceptorSafety(GasInterceptorSafetyTest, HondaButtonEnableBase, TestHondaNidecSafetyBase):
  """
    Covers the Honda Nidec safety mode with alt SCM messages and gas interceptor, switches to a button-enable car
  """
  DBC = "acura_ilx_2016_can_generated"
  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT

  TX_MSGS = HONDA_N_COMMON_TX_MSGS + [[0x200, 0]]
  INTERCEPTOR_THRESHOLD = 492
  GAS_PRESSED_THRESHOLD = 492

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.GAS_INTERCEPTOR
    super().setUp()

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on, "COUNTER": self.cnt_acc_state % 4}
    self.__class__.cnt_acc_state += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons, "MAIN_ON": main_on, "COUNTER": self.cnt_button % 4}
    self.__class__.cnt_button += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)
# ********************* Honda Bosch **********************
class TestHondaBoschSafetyBase(HondaBase):
  DBC = "honda_civic_hatchback_ex_2017_can_generated"
  SAFETY_MODEL = CarParams.SafetyModel.hondaBosch

  PT_BUS = 1
  STEER_BUS = 0
  BUTTONS_BUS = 1

  TX_MSGS = [[0xE4, 0], [0xE5, 0], [0x296, 1], [0x33D, 0], [0x33DA, 0], [0x33DB, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0xE5, 0x33D, 0x33DA, 0x33DB]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0xE5, 0x33D, 0x33DA, 0x33DB)}  # STEERING_CONTROL, BOSCH_SUPPLEMENTAL_1

  def _alt_brake_msg(self, brake):
    values = {"BRAKE_PRESSED": brake}
    return self.packer.make_can_msg_safety("BRAKE_MODULE", self.PT_BUS, values)

  def test_spam_cancel_safety_check(self):
    self.safety.set_controls_allowed(0)
    self.assertTrue(self._tx(self._button_msg(Btn.CANCEL, bus=self.BUTTONS_BUS)))
    self.assertFalse(self._tx(self._button_msg(Btn.RESUME, bus=self.BUTTONS_BUS)))
    self.assertFalse(self._tx(self._button_msg(Btn.SET, bus=self.BUTTONS_BUS)))
    # do not block resume if we are engaged already
    self.safety.set_controls_allowed(1)
    self.assertTrue(self._tx(self._button_msg(Btn.RESUME, bus=self.BUTTONS_BUS)))
class TestHondaBoschAltBrakeSafetyBase(TestHondaBoschSafetyBase):
  """
    Base Bosch safety test class with an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.ALT_BRAKE

  def _user_brake_msg(self, brake):
    return self._alt_brake_msg(brake)

  def test_alt_brake_rx_hook(self):
    self.safety.set_honda_alt_brake_msg(1)
    self.safety.set_controls_allowed(1)
    msg = self._alt_brake_msg(0)
    self.assertTrue(self._rx(msg))
    msg[0].data[2] = msg[0].data[2] & 0xF0  # invalidate checksum
    self.assertFalse(self._rx(msg))
    self.assertFalse(self.safety.get_controls_allowed())

  def test_alt_disengage_on_brake(self):
    self.safety.set_honda_alt_brake_msg(1)
    self.safety.set_controls_allowed(1)
    self._rx(self._alt_brake_msg(1))
    self.assertFalse(self.safety.get_controls_allowed())

    self.safety.set_honda_alt_brake_msg(0)
    self.safety.set_controls_allowed(1)
    self._rx(self._alt_brake_msg(1))
    self.assertTrue(self.safety.get_controls_allowed())
class TestHondaBoschSafety(HondaPcmEnableBase, TestHondaBoschSafetyBase):
  """
    Covers the Honda Bosch safety mode with stock longitudinal
  """

  def test_supplemental_control(self):
    self.assertTrue(self._tx(common.make_msg(0, 0xE5, dat=(0x10800004).to_bytes(8, "little"))))


class TestHondaBoschAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch safety mode with stock longitudinal and an alternate brake message
  """
class TestHondaBoschLongSafety(HondaButtonEnableBase, TestHondaBoschSafetyBase):
  """
    Covers the Honda Bosch safety mode with longitudinal control
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_LONG

  NO_GAS = -30000
  MAX_GAS = 2000
  MAX_ACCEL = 2.0  # accel is used for brakes, but openpilot can set positive values
  MIN_ACCEL = -3.5

  STEER_BUS = 1
  TX_MSGS = [[0xE4, 1], [0x1DF, 1], [0x1EF, 1], [0x1FA, 1], [0x30C, 1], [0x33D, 1], [0x33DA, 1], [0x33DB, 1], [0x39F, 1], [0x18DAB0F1, 1]]
  FWD_BLACKLISTED_ADDRS = {}
  # 0x1DF is to test that radar is disabled
  RELAY_MALFUNCTION_ADDRS = {1: (0xE4, 0x1DF, 0x33D, 0x33DA, 0x33DB)}  # STEERING_CONTROL, ACC_CONTROL

  def _send_gas_brake_msg(self, gas, accel):
    values = {
      "GAS_COMMAND": gas,
      "ACCEL_COMMAND": accel,
      "BRAKE_REQUEST": accel < 0,
    }
    return self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)

  # Longitudinal doesn't need to send buttons
  def test_spam_cancel_safety_check(self):
    pass

  def test_diagnostics(self):
    tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x02\x3E\x80\x00\x00\x00\x00\x00")
    self.assertTrue(self._tx(tester_present))

    not_tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\xAA\xAA\x00\x00\x00\x00\x00")
    self.assertFalse(self._tx(not_tester_present))

  def test_gas_safety_check(self):
    for controls_allowed in [True, False]:
      for gas in np.arange(self.NO_GAS, self.MAX_GAS + 2000, 100):
        accel = 0 if gas < 0 else gas / 1000
        self.safety.set_controls_allowed(controls_allowed)
        send = (controls_allowed and 0 <= gas <= self.MAX_GAS) or gas == self.NO_GAS
        self.assertEqual(send, self._tx(self._send_gas_brake_msg(gas, accel)), (controls_allowed, gas, accel))

  def test_brake_safety_check(self):
    for controls_allowed in [True, False]:
      for accel in np.arange(self.MIN_ACCEL - 1, self.MAX_ACCEL + 1, 0.01):
        accel = round(accel, 2)  # floats might not hit exact boundary conditions without rounding
        self.safety.set_controls_allowed(controls_allowed)
        send = self.MIN_ACCEL <= accel <= self.MAX_ACCEL if controls_allowed else accel == 0
        self.assertEqual(send, self._tx(self._send_gas_brake_msg(self.NO_GAS, accel)), (controls_allowed, accel))

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_STATUS": 1}, {"AEB_PREPARE": 1}, {"AEB_BRAKING": 1}):
        values = {"GAS_COMMAND": self.NO_GAS, "ACCEL_COMMAND": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._send_gas_brake_msg(self.NO_GAS, 0)))
class TestHondaBoschRadarlessSafetyBase(TestHondaBoschSafetyBase):
  """Base class for radarless Honda Bosch"""
  DBC = "honda_bosch_radarless_generated"

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 2  # camera controls ACC, need to send buttons on bus 2

  TX_MSGS = [[0xE4, 0], [0x296, 2], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D)}  # STEERING_CONTROL
class TestHondaBoschRadarlessSafety(HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS
class TestHondaBoschRadarlessAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal and an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.ALT_BRAKE
class TestHondaBoschRadarlessLongSafety(common.LongitudinalAccelSafetyTest, HondaButtonEnableBase,
                                        TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with longitudinal control
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.BOSCH_LONG

  TX_MSGS = [[0xE4, 0], [0x33D, 0], [0x1C8, 0], [0x30C, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D, 0x1C8, 0x30C]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x1C8, 0x30C, 0x33D)}

  def _accel_msg(self, accel):
    values = {
      "ACCEL_COMMAND": accel,
    }
    return self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)

  def test_block_aeb(self):
    for controls_allowed in [True, False]:
      self.safety.set_controls_allowed(controls_allowed)
      for aeb_signals in ({"AEB_STATUS": 1}, {"AEB_PREPARE": 1}, {"AEB_BRAKING": 1}):
        values = {"ACCEL_COMMAND": 0, **aeb_signals}
        msg = self.packer.make_can_msg_safety("ACC_CONTROL", self.PT_BUS, values)
        self.assertFalse(self._tx(msg), msg=aeb_signals)
      self.assertTrue(self._tx(self._accel_msg(0)))

  # Longitudinal doesn't need to send buttons
  def test_spam_cancel_safety_check(self):
    pass
class TestHondaBoschCANFDSafetyBase(TestHondaBoschSafetyBase):
  """Base class for CANFD Honda Bosch"""
  DBC = "honda_common_canfd_generated"

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  TX_MSGS = [[0xE4, 0], [0x296, 0], [0x296, 2], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D)}

  # openpilot sends the camera (bus 2) its own copy of the car's SCM_BUTTONS, with an LKAS press left out. The only
  # frames allowed there repeat one of the car's last two frames; while engaged, an LKAS press may be added

  cnt_scm_buttons = 0

  def _scm_buttons_msg(self, buttons=Btn.NONE, setting=0, ambient=130, ones=1, bus=0):
    values = {"CRUISE_BUTTONS": buttons, "CRUISE_SETTING": setting, "AMBIENT_LIGHT_MAYBE": ambient, "ONES_BOH": ones}
    if bus == self.PT_BUS:
      # the car's frames keep their own counter sequence, whatever openpilot sends in between
      values["COUNTER"] = self.__class__.cnt_scm_buttons % 4
      self.__class__.cnt_scm_buttons += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)

  def _tx_copy(self, engaged=False, **values):
    # a frame from openpilot to the camera
    self.safety.set_controls_allowed(engaged)
    return self._tx(self._scm_buttons_msg(bus=2, **values))

  def _fresh(self):
    return self.safety.safety_a.state.honda_op_buttons_fresh

  def test_buttons_fwd(self):
    # the car's SCM_BUTTONS forward to the camera unless openpilot's copies are getting through, engaged or not
    for engaged in (False, True):
      with self.subTest(engaged=engaged):
        self._reset_safety_hooks()
        self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
        self._rx(self._scm_buttons_msg())
        self.assertTrue(self._tx_copy(engaged))
        self.assertEqual(10, self._fresh())
        self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

        # each SCM_BUTTONS from the car ages the copy by one: still blocked on the last tick, forwarded after it
        for _ in range(9):
          self._rx(self._scm_buttons_msg())
        self.assertEqual(1, self._fresh())
        self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
        self._rx(self._scm_buttons_msg())
        self.assertEqual(0, self._fresh())
        self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
        self._rx(self._scm_buttons_msg())
        self.assertEqual(0, self._fresh())

        # the next copy starts the block again, with main cruise off too
        self._rx(self._acc_state_msg(False))
        self.assertTrue(self._tx_copy(engaged))
        self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

  def test_buttons_fwd_scope(self):
    # with openpilot's copies getting through, only SCM_BUTTONS from the car (bus 0) is blocked. Other messages from the
    # car, and anything from the camera, keep forwarding
    self._rx(self._scm_buttons_msg())
    self.assertTrue(self._tx_copy())
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x295))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x297))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x1A6))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, 0x296))
    self.assertEqual(-1, self.safety.safety_fwd_hook(1, 0x296))  # nothing is forwarded from bus 1

  def test_stock_buttons_state(self):
    # the car's last two frames are kept, signal bits only: counter and checksum don't count
    state = self.safety.safety_a.state
    self.assertFalse(state.honda_stock_buttons_valid)
    self.assertFalse(state.honda_stock_buttons_prev_valid)
    self._rx(self._scm_buttons_msg(Btn.SET, setting=3, ambient=0x55))
    self.assertTrue(state.honda_stock_buttons_valid)
    self.assertFalse(state.honda_stock_buttons_prev_valid)
    self.assertEqual(0x6C005580, state.honda_stock_buttons)
    self._rx(self._scm_buttons_msg(Btn.SET, setting=3, ambient=0x55))
    self.assertTrue(state.honda_stock_buttons_prev_valid)
    self.assertEqual(0x6C005580, state.honda_stock_buttons_prev)
    self.assertEqual(0x6C005580, state.honda_stock_buttons)
    self._rx(self._scm_buttons_msg(ones=0))
    self.assertEqual(0x6C005580, state.honda_stock_buttons_prev)
    self.assertEqual(0x00008200, state.honda_stock_buttons)

  def test_stock_buttons_only_from_0x296(self):
    # the buttons rx check also accepts Nidec's 0x1A6 SCM_BUTTONS (8 bytes), but such a frame is never kept for the copy
    ilx_packer = common.CANPackerSafety("acura_ilx_2016_can_generated")
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._rx(ilx_packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, {"CRUISE_BUTTONS": Btn.MAIN})))
    self.assertFalse(self.safety.get_controls_allowed())  # it was read as a button frame
    self.assertFalse(self.safety.safety_a.state.honda_stock_buttons_valid)
    for engaged in (False, True):
      self.assertFalse(self._tx_copy(engaged, buttons=Btn.MAIN, ambient=0, ones=0))

  def test_buttons_copy_needs_stock_frame(self):
    # before a frame from the car has been seen (e.g. after a mode change), nothing is a copy, engaged or not
    for engaged in (False, True):
      self.assertFalse(self._tx_copy(engaged))
      self.assertFalse(self._tx_copy(engaged, ambient=0, ones=0))
      self.assertFalse(self._tx_copy(engaged, buttons=Btn.CANCEL))
      self.assertFalse(self._tx_copy(engaged, setting=1))
    self.assertEqual(0, self._fresh())

  def test_buttons_copy_tx(self):
    # an exact copy of what the driver is pressing is allowed, and anything else isn't, engaged or not
    for buttons in (Btn.NONE, Btn.MAIN, Btn.CANCEL, Btn.SET, Btn.RESUME, 5, 6, 7):
      for setting in (0, 2, 3):
        for ambient in (0, 127, 130, 255):
          for engaged in (False, True):
            with self.subTest(buttons=buttons, setting=setting, ambient=ambient, engaged=engaged):
              self._reset_safety_hooks()
              self._rx(self._scm_buttons_msg(buttons, setting, ambient))
              self._rx(self._scm_buttons_msg(buttons, setting, ambient))
              self.assertTrue(self._tx_copy(engaged, buttons=buttons, setting=setting, ambient=ambient))
              for other in range(8):
                if other != buttons:
                  self.assertFalse(self._tx_copy(engaged, buttons=other, setting=setting, ambient=ambient))
              for other in range(4):
                if other != setting:
                  # the one thing openpilot may add is an LKAS press, and only while engaged
                  self.assertEqual(engaged and other == 1, self._tx_copy(engaged, buttons=buttons, setting=other, ambient=ambient))
              for other in (ambient ^ 0x01, ambient ^ 0x80):
                self.assertFalse(self._tx_copy(engaged, buttons=buttons, setting=setting, ambient=other))
                self.assertFalse(self._tx_copy(engaged, buttons=buttons, setting=1, ambient=other))
              self.assertFalse(self._tx_copy(engaged, buttons=buttons, setting=setting, ambient=ambient, ones=0))

  def test_buttons_copy_lkas_left_out(self):
    # the driver's LKAS press (CRUISE_SETTING 1) is the one thing a copy leaves out
    for buttons in (Btn.NONE, Btn.SET):
      self._reset_safety_hooks()
      self._rx(self._scm_buttons_msg(buttons, setting=1))
      self.assertTrue(self._tx_copy(buttons=buttons, setting=0))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=1))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=2))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=3))
      # engaged: left out the same way, or openpilot's own press
      self.assertTrue(self._tx_copy(True, buttons=buttons, setting=0))
      self.assertTrue(self._tx_copy(True, buttons=buttons, setting=1))
      self.assertFalse(self._tx_copy(True, buttons=buttons, setting=2))
      self.assertFalse(self._tx_copy(True, buttons=buttons, setting=3))
    # when the driver isn't pressing it, LKAS in a copy is refused too, and so is LKAS added to a cancel
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg())
    self.assertFalse(self._tx_copy(setting=1))
    self.assertFalse(self._tx_copy(buttons=Btn.CANCEL, setting=1))

  def test_buttons_lkas_press_engaged(self):
    # engaged, openpilot may press LKAS itself (to switch the camera's lane keeping off), on top of whatever the
    # driver is pressing, and nothing else
    for buttons, setting in ((Btn.NONE, 0), (Btn.RESUME, 0), (Btn.NONE, 3), (Btn.SET, 2)):
      with self.subTest(buttons=buttons, setting=setting):
        self._reset_safety_hooks()
        self._rx(self._scm_buttons_msg(buttons, setting))
        self.assertFalse(self._tx_copy(False, buttons=buttons, setting=1))
        self.assertEqual(0, self._fresh())
        self.assertTrue(self._tx_copy(True, buttons=buttons, setting=1))
        self.assertEqual(10, self._fresh())
        self.assertFalse(self._tx_copy(True, buttons=Btn.MAIN, setting=1))
        self.assertFalse(self._tx_copy(True, buttons=buttons, setting=1, ambient=131))
        self.assertFalse(self._tx_copy(True, buttons=buttons, setting=1, ones=0))

  def test_buttons_copy_trails_by_one(self):
    # the copy can trail the car by one frame, so a copy of the previous frame is allowed and one from two frames back isn't
    for engaged in (False, True):
      with self.subTest(engaged=engaged):
        self._reset_safety_hooks()
        self._rx(self._scm_buttons_msg())
        self._rx(self._scm_buttons_msg(Btn.SET))
        self.assertTrue(self._tx_copy(engaged, buttons=Btn.SET))
        self.assertTrue(self._tx_copy(engaged))
        self._rx(self._scm_buttons_msg(ambient=131))
        self.assertTrue(self._tx_copy(engaged, ambient=131))
        self.assertTrue(self._tx_copy(engaged, buttons=Btn.SET))
        self.assertFalse(self._tx_copy(engaged))
        self._rx(self._scm_buttons_msg(ambient=131))
        self.assertTrue(self._tx_copy(engaged, ambient=131))
        self.assertFalse(self._tx_copy(engaged, buttons=Btn.SET))

  def test_buttons_copy_unnamed_bits(self):
    # the bits no signal covers are 0 in the car's frames, and a copy must leave them 0. Changing any other bit of a
    # copy, except COUNTER and CHECKSUM (byte 3 bits 5-0), makes it no longer a copy
    for engaged in (False, True):
      self._reset_safety_hooks()
      self._rx(self._scm_buttons_msg(setting=2))
      self._rx(self._scm_buttons_msg(setting=2))
      msg = self._scm_buttons_msg(setting=2, bus=2)  # keep the packet alive while reading its data
      dat = bytes(msg[0].data)[:4]
      self.safety.set_controls_allowed(engaged)
      self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x296, 2, dat)))
      for byte in range(4):
        for bit in range(8):
          noisy = bytearray(dat)
          noisy[byte] ^= 1 << bit
          counter_or_checksum = byte == 3 and bit < 6
          self.assertEqual(counter_or_checksum, self._tx(libsafety_py.make_CANPacket(0x296, 2, bytes(noisy))), f"{engaged=} {byte=} {bit=}")

  def test_buttons_copy_freshness(self):
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg())
    # only a copy is allowed, and only a copy keeps the car's own frames blocked
    for engaged in (False, True):
      self.assertFalse(self._tx_copy(engaged, buttons=Btn.CANCEL))
      self.assertFalse(self._tx_copy(engaged, buttons=Btn.SET))
    self.assertEqual(0, self._fresh())
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
    self.assertTrue(self._tx_copy())
    self.assertEqual(10, self._fresh())
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    # the same frame to the car's side (bus 0) is a different message. It isn't allowed as a copy, and it is no top-up
    self._rx(self._scm_buttons_msg())
    self.assertFalse(self._tx(self._scm_buttons_msg(bus=0)))
    self.assertEqual(9, self._fresh())
    # openpilot stuck on a stale copy: once the driver's frames change, it's refused and the block runs out
    self._rx(self._scm_buttons_msg(ambient=10))
    self._rx(self._scm_buttons_msg(ambient=10))
    for _ in range(6):
      self.assertFalse(self._tx_copy())
      self._rx(self._scm_buttons_msg(ambient=10))
    self.assertEqual(1, self._fresh())
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self._rx(self._scm_buttons_msg(ambient=10))
    self.assertEqual(0, self._fresh())
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

  def test_buttons_copy_expires(self):
    # the car's frames are forgotten once it has been silent for 0.4 s, so a button held in its last frame can't be
    # repeated to the camera while it stays silent
    state = self.safety.safety_a.state
    for engaged in (False, True):
      with self.subTest(engaged=engaged):
        self._reset_safety_hooks()
        self.safety.set_timer(1_000_000)
        self._rx(self._scm_buttons_msg(Btn.RESUME))
        self._rx(self._scm_buttons_msg(Btn.RESUME))
        self.safety.set_timer(1_400_000)
        self.assertTrue(self._tx_copy(engaged, buttons=Btn.RESUME))
        self.assertTrue(state.honda_stock_buttons_valid and state.honda_stock_buttons_prev_valid)
        self.safety.set_timer(1_400_001)
        self.assertFalse(self._tx_copy(engaged, buttons=Btn.RESUME))
        self.assertFalse(state.honda_stock_buttons_valid or state.honda_stock_buttons_prev_valid)
        # the frames stay forgotten, not only while the clock says so, because the microsecond clock wraps every 71 minutes
        self.safety.set_timer(1_000_000)
        self.assertFalse(self._tx_copy(engaged, buttons=Btn.RESUME))
        # the car's next frame starts it again, at the time it arrives
        self.safety.set_timer(5_000_000)
        self._rx(self._scm_buttons_msg(Btn.RESUME))
        self.assertTrue(self._tx_copy(engaged, buttons=Btn.RESUME))
        self.assertEqual(5_000_000, state.honda_stock_buttons_ts)
        self.assertFalse(state.honda_stock_buttons_prev_valid)
    self.safety.set_timer(0)

  def test_buttons_copy_expires_unasked(self):
    # the forgetting doesn't wait for openpilot to offer a frame. When the car's frames come back after a silence, the
    # one from before it doesn't count as the frame before the new one, however long the silence was
    state = self.safety.safety_a.state
    for engaged in (False, True):
      for silence, kept in ((400_000, True), (400_001, False), (2_000_000, False), (600_000_000, False)):
        with self.subTest(engaged=engaged, silence=silence):
          self._reset_safety_hooks()
          self.safety.set_timer(1_000_000)
          self._rx(self._scm_buttons_msg(Btn.SET))
          self._rx(self._scm_buttons_msg(Btn.SET))
          self.safety.set_timer(1_000_000 + silence)
          self._rx(self._scm_buttons_msg())  # the car is back, with nothing pressed
          self.assertTrue(state.honda_stock_buttons_valid)
          self.assertEqual(kept, state.honda_stock_buttons_prev_valid)
          self.assertEqual(kept, self._tx_copy(engaged, buttons=Btn.SET))
          self.assertTrue(self._tx_copy(engaged))
    self.safety.set_timer(0)

  def test_buttons_copy_expires_with_the_car_still_heard(self):
    # any other message from the car notices that the buttons have stopped, so their last frames are gone long before
    # the microsecond clock wraps (71 minutes) and would make them look new again
    state = self.safety.safety_a.state
    for engaged in (False, True):
      with self.subTest(engaged=engaged):
        self._reset_safety_hooks()
        self.safety.set_timer(1_000_000)
        self._rx(self._scm_buttons_msg(Btn.RESUME))
        self._rx(self._scm_buttons_msg(Btn.RESUME))
        self.safety.set_timer(1_400_000)
        self._rx(self._speed_msg(0))
        self.assertTrue(state.honda_stock_buttons_valid and state.honda_stock_buttons_prev_valid)
        self.safety.set_timer(1_400_001)
        self._rx(self._speed_msg(0))
        self.assertFalse(state.honda_stock_buttons_valid or state.honda_stock_buttons_prev_valid)
        self.safety.set_timer((1_000_000 + 2**32 + 100_000) % 2**32)  # one wrap and 0.1 s after the last frame
        self.assertFalse(self._tx_copy(engaged, buttons=Btn.RESUME))
    self.safety.set_timer(0)

  def test_buttons_fwd_counts_valid_frames(self):
    # the block on the car's frames is counted down in frames that pass the checksum and counter check. One that
    # doesn't is neither kept for the copy nor counted
    self._rx(self._scm_buttons_msg())
    self.assertTrue(self._tx_copy())
    self.assertEqual(10, self._fresh())
    msg = self._scm_buttons_msg(Btn.SET, bus=2)  # keep the packet alive while reading its data
    dat = bytearray(bytes(msg[0].data)[:4])
    dat[3] ^= 0x01  # a wrong checksum
    for _ in range(12):
      self.assertFalse(self._rx(libsafety_py.make_CANPacket(0x296, 0, bytes(dat))))
    self.assertEqual(10, self._fresh())
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self.assertFalse(self._tx_copy(buttons=Btn.SET))
    self.assertTrue(self._tx_copy())

  def test_buttons_tx_car_side(self):
    # openpilot's own button presses still go to the car's side (bus 0) under the usual rule, as on every Bosch: only
    # cancel while not engaged. They aren't checked against the car's frames, seen or not, and don't keep the car's
    # frames from the camera
    for _ in range(2):
      self.safety.set_controls_allowed(False)
      self.assertTrue(self._tx(self._scm_buttons_msg(Btn.CANCEL, bus=0)))
      self.assertFalse(self._tx(self._scm_buttons_msg(Btn.SET, bus=0)))
      self.assertFalse(self._tx(self._scm_buttons_msg(Btn.RESUME, bus=0)))
      self._rx(self._scm_buttons_msg())
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._scm_buttons_msg(Btn.RESUME, ambient=0, ones=0, bus=0)))
    self.assertEqual(0, self._fresh())


class TestHondaBoschCANFDSafety(HondaPcmEnableBase, TestHondaBoschCANFDSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with stock longitudinal
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD
class TestHondaBoschCANFDAltBrakeSafety(HondaPcmEnableBase, TestHondaBoschCANFDSafetyBase, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with stock longitudinal and an alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.ALT_BRAKE
class TestHondaBoschCANFDLongSafety(TestHondaBoschCANFDSafetyBase, TestHondaBoschLongSafety, TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with longitudinal control, as the car that has it uses it: with an
    alternate brake message
  """
  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.BOSCH_LONG | HondaSafetyFlags.ALT_BRAKE

  # the radar's display messages go to the car and to the camera
  RADAR_DISPLAY_ADDRS = (0x310, 0x6CD5558, 0x6CD5559, 0xF31AA52, 0xF31AA5C, 0x1A45AA4E)
  RADAR_ADDR = 0x18DAB0F1
  RADAR_REPLY_ADDR = 0x18DAF1B0

  TX_MSGS = [[0xE4, 0], [0x1DF, 0], [0x1EF, 0], [0x296, 2], [0x30C, 0], [0x33D, 0],
             *[[addr, bus] for addr in RADAR_DISPLAY_ADDRS for bus in (0, 2)], [RADAR_ADDR, 0]]
  FWD_BLACKLISTED_ADDRS = {0: [RADAR_REPLY_ADDR], 2: [0xE4, 0x1DF, 0x33D]}
  # 0x1DF is to test that radar is disabled
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x1DF, 0x33D)}

  TESTER_PRESENT = b"\x02\x3E\x80\x00\x00\x00\x00\x00"
  EXTENDED_SESSION = b"\x02\x10\x03\x00\x00\x00\x00\x00"
  STOP_TRANSMITTING = b"\x03\x28\x83\x03\x00\x00\x00\x00"

  def _radar_request(self, dat, bus=0):
    return self._tx(libsafety_py.make_CANPacket(self.RADAR_ADDR, bus, dat))

  def test_diagnostics(self):
    # tester present keeps the radar silenced. Here the radar is silenced after the safety mode is set, so the two
    # requests that silence it are allowed too, engaged or not
    super().test_diagnostics()
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      for request in (self.TESTER_PRESENT, self.EXTENDED_SESSION, self.STOP_TRANSMITTING):
        self.assertTrue(self._radar_request(request), request.hex())
        # on the car's side only, and in a frame of exactly 8 bytes. Nothing shorter is allowed, and nothing longer that
        # could carry more behind the request
        for bus in (1, 2):
          self.assertFalse(self._radar_request(request, bus=bus), (request.hex(), bus))
        for length in (4, 7, 12, 16, 64):
          self.assertFalse(self._radar_request(request[:length].ljust(length, b"\x00")), (request.hex(), length))

  def test_diagnostics_need_the_longitudinal_flag(self):
    # with the car's own cruise the radar is left alone: nothing may be sent to it, engaged or not, on any bus
    for param in (HondaSafetyFlags.BOSCH_CANFD, HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.ALT_BRAKE):
      self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, param)
      self.safety.init_tests()
      for controls_allowed in (False, True):
        self.safety.set_controls_allowed(controls_allowed)
        for request in (self.TESTER_PRESENT, self.EXTENDED_SESSION, self.STOP_TRANSMITTING):
          for bus in (0, 1, 2):
            self.assertFalse(self._radar_request(request, bus=bus), (param, request.hex(), bus))

  def test_diagnostics_nothing_else(self):
    # all 8 bytes count: one bit off any of the three requests and it is refused
    for request in (self.TESTER_PRESENT, self.EXTENDED_SESSION, self.STOP_TRANSMITTING):
      for byte in range(8):
        for bit in range(8):
          other = bytearray(request)
          other[byte] ^= 1 << bit
          self.assertFalse(self._radar_request(bytes(other)), other.hex())

    # refused in particular: anything that makes the radar transmit again, another session, a reset, clearing fault
    # codes, stop transmitting with a reply, and any of the allowed requests with another length byte
    for request in (b"\x03\x28\x80\x03", b"\x03\x28\x00\x03", b"\x03\x28\x03\x03", b"\x03\x28\x81\x03", b"\x03\x28\x83\x01",
                    b"\x02\x10\x01", b"\x02\x10\x02", b"\x02\x10\x83", b"\x02\x11\x01", b"\x04\x14\xFF\xFF\xFF",
                    b"\x02\x3E\x00", b"\x03\x3E\x80", b"\x03\x10\x03", b"\x02\x28\x83\x03", b""):
      self.assertFalse(self._radar_request(request.ljust(8, b"\x00")), request.hex())

  def test_diagnostics_other_bosch(self):
    # on the other Bosch cars the radar is silenced before the safety mode is set: only tester present is allowed
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, HondaSafetyFlags.BOSCH_LONG)
    self.safety.init_tests()
    self.assertTrue(self._radar_request(self.TESTER_PRESENT, bus=1))
    self.assertFalse(self._radar_request(self.EXTENDED_SESSION, bus=1))
    self.assertFalse(self._radar_request(self.STOP_TRANSMITTING, bus=1))

  def test_radar_display_msgs(self):
    # the messages openpilot sends in the silenced radar's place, to the car and to the camera. They are for the dash
    # and carry no command, so they aren't tied to being engaged
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      for addr in self.RADAR_DISPLAY_ADDRS:
        for bus in (0, 2):
          self.assertTrue(self._tx(common.make_msg(bus, addr, 8)), (hex(addr), bus))
        self.assertFalse(self._tx(common.make_msg(1, addr, 8)), hex(addr))
        self.assertFalse(self._tx(common.make_msg(0, addr, 4)), hex(addr))

  def test_radar_display_msgs_not_checked_for_relay(self):
    # only the gas and brake command shows that the radar is still transmitting, and none of its messages is kept
    # from the camera
    for addr in self.RADAR_DISPLAY_ADDRS + (0x1EF, 0x30C):
      for bus in (0, 2):
        self._rx(common.make_msg(bus, addr, 8))
        self.assertFalse(self.safety.get_relay_malfunction(), (hex(addr), bus))
      self.assertEqual(2, self.safety.safety_fwd_hook(0, addr), hex(addr))

  def test_radar_reply_fwd(self):
    # the radar's replies to openpilot's requests stay on the car's side; whatever else is on that address pair doesn't
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, self.RADAR_REPLY_ADDR))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, self.RADAR_REPLY_ADDR))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, self.RADAR_ADDR))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, self.RADAR_REPLY_ADDR - 0x100))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, self.RADAR_REPLY_ADDR + 0x100))

    # with stock longitudinal there are no such requests, and the replies are forwarded like anything else
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, HondaSafetyFlags.BOSCH_CANFD)
    self.safety.init_tests()
    self.assertEqual(2, self.safety.safety_fwd_hook(0, self.RADAR_REPLY_ADDR))

    # and it is this car's rule only
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaBosch, HondaSafetyFlags.RADARLESS | HondaSafetyFlags.BOSCH_LONG)
    self.safety.init_tests()
    self.assertEqual(2, self.safety.safety_fwd_hook(0, self.RADAR_REPLY_ADDR))

  def test_buttons_tx_car_side(self):
    # with openpilot longitudinal there is no cruise of the car's to cancel or resume: no button goes to the car's side
    for _ in range(2):
      for controls_allowed in (False, True):
        self.safety.set_controls_allowed(controls_allowed)
        for buttons in (Btn.NONE, Btn.CANCEL, Btn.SET, Btn.RESUME):
          self.assertFalse(self._tx(self._scm_buttons_msg(buttons, bus=0)), (controls_allowed, buttons))
      self._rx(self._scm_buttons_msg())
    self.assertEqual(0, self._fresh())


class TestHondaNidecHybridSafety(TestHondaNidecPcmSafety):
  """
    Covers the Honda Nidec safety mode with hybrid brake
  """

  BRAKE_SIG = "COMPUTER_BRAKE_HYBRID"
  DBC = "honda_clarity_hybrid_2018_can_generated"

  def setUp(self):
    self._safety_param_sp = HondaSafetyFlagsSP.NIDEC_HYBRID
    super().setUp()
if __name__ == "__main__":
  unittest.main()
