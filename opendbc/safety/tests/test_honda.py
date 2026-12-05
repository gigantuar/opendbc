#!/usr/bin/env python3
import unittest
import numpy as np
from collections.abc import Callable

from opendbc.car.honda.values import HondaSafetyFlags
from opendbc.safety.tests.libsafety import libsafety_py
import opendbc.safety.tests.common as common
from opendbc.safety.tests.common import MAX_WRONG_COUNTERS
from opendbc.car.structs import CarParams
from opendbc.safety.tests.gas_interceptor_common import GasInterceptorSafetyTest

from opendbc.sunnypilot.car.honda.values_ext import HondaSafetyFlagsSP

# 0x1A6 (SCM_BUTTONS): cancel while disengaged, any button while engaged; not on the RLX steer-bus bridge list
HONDA_N_COMMON_TX_MSGS = [[0xE4, 0], [0x194, 0], [0x1FA, 0], [0x30C, 0], [0x33D, 0], [0x1A6, 0]]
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
#  * Bosch CANFD
#    * Bosch CANFD with Longitudinal Support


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

  def _scm_buttons_1a6_msg(self, buttons):
    # SCM_BUTTONS at 0x1A6 (the ILX layout), whatever address this class's DBC gives SCM_BUTTONS
    packer = common.CANPackerSafety("acura_ilx_2016_can_generated")
    return packer.make_can_msg_safety("SCM_BUTTONS", 0, {"CRUISE_BUTTONS": buttons})

  def test_spam_cancel_safety_check(self):
    # openpilot may send SCM_BUTTONS (0x1A6, bus 0) on Nidec, but only the cancel button while disengaged,
    # lateral-only (MADS) included, so it can never engage the stock cruise by itself; any button once engaged
    for controls_allowed, lateral in ((False, False), (False, True), (True, False)):
      self.safety.set_controls_allowed(controls_allowed)
      self.safety.set_controls_allowed_lateral(lateral)
      for btn in (Btn.NONE, Btn.MAIN, Btn.CANCEL, Btn.SET, Btn.RESUME):
        allowed = controls_allowed or btn == Btn.CANCEL
        self.assertEqual(allowed, self._tx(self._scm_buttons_1a6_msg(btn)), f"{controls_allowed=} {lateral=} {btn=}")

  def _driver_gas_on(self):
    self._rx(self._user_gas_msg(1))

  def _driver_gas_off(self):
    self._rx(self._user_gas_msg(0))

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

  def test_acc_hud_gas_pressed_passthrough(self):
    # the carcontroller mirrors the driver's pedal onto ACC_HUD during a gas override; blocking it
    # makes the PCM drop ACC_STATUS, so the speed/gas checks are waived while the pedal is pressed
    self.safety.set_controls_allowed(True)
    self._driver_gas_on()
    self.assertTrue(self.safety.get_gas_pressed_prev())
    for pcm_gas in (0, 1, self.MAX_GAS, 255):
      for pcm_speed in (0, 1, 99):
        self.assertTrue(self._tx(self._send_acc_hud_msg(pcm_gas, pcm_speed)))

    # pedal released: back to the standard limits
    self._driver_gas_off()
    self.assertFalse(self.safety.get_gas_pressed_prev())
    self.assertTrue(self._tx(self._send_acc_hud_msg(self.MAX_GAS, 99)))
    self.assertFalse(self._tx(self._send_acc_hud_msg(self.MAX_GAS + 1, 0)))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self._send_acc_hud_msg(1, 0)))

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
          if (not controls_allowed) and (brake != 0):
            self._tx(self._send_brake_msg(0))  # drop one-shot grace from the engaged sample
          if fwd_brake:
            send = False  # block openpilot brake msg when fwd'ing stock msg
          elif controls_allowed:
            send = self.MAX_BRAKE >= brake >= 0
          else:
            send = brake == 0
          self.assertEqual(send, self._tx(self._send_brake_msg(brake)))

    # Inactive brake must pass when gas blocks longitudinal actuation
    self.safety.set_honda_fwd_brake(False)
    self.safety.set_controls_allowed(True)
    self.safety.set_gas_pressed_prev(True)
    self.assertFalse(self.safety.get_longitudinal_allowed())
    self.assertTrue(self._tx(self._send_brake_msg(0)))
    self.assertFalse(self._tx(self._send_brake_msg(1)))

  def test_brake_release_ramp_when_longitudinal_not_allowed(self):
    # once longitudinal is disallowed the only nonzero brake frames that pass are a ramp down from the
    # last value the bus saw, at least 32 counts per frame, matching the carcontroller release law
    def disallow(by_gas):
      if by_gas:
        self._driver_gas_on()
        self.assertTrue(self.safety.get_controls_allowed())
      else:
        self.safety.set_controls_allowed(False)
      self.assertFalse(self.safety.get_longitudinal_allowed())

    for by_gas in (True, False):
      self.safety.set_controls_allowed(True)
      self._driver_gas_off()
      self.assertTrue(self._tx(self._send_brake_msg(148)))
      disallow(by_gas)

      if by_gas:
        # one grace frame at the pre-override level, then holding or raising is blocked
        self.assertTrue(self._tx(self._send_brake_msg(148)))
        self.assertFalse(self._tx(self._send_brake_msg(148)))
      else:
        self.assertTrue(self._tx(self._send_brake_msg(148)))
        self.assertFalse(self._tx(self._send_brake_msg(148)))
      self.assertFalse(self._tx(self._send_brake_msg(150)))
      # a rejected frame does not move the reference: this is still a 32 step from 148
      self.assertTrue(self._tx(self._send_brake_msg(116)))
      self.assertTrue(self._tx(self._send_brake_msg(84)))
      # too small a step is blocked, and does not move the reference
      self.assertFalse(self._tx(self._send_brake_msg(70)))
      self.assertFalse(self._tx(self._send_brake_msg(68)))
      self.assertTrue(self._tx(self._send_brake_msg(52)))
      self.assertTrue(self._tx(self._send_brake_msg(20)))
      self.assertTrue(self._tx(self._send_brake_msg(0)))
      # the ramp is over: nothing nonzero passes until longitudinal is allowed again
      self.assertFalse(self._tx(self._send_brake_msg(16)))
      self.assertFalse(self._tx(self._send_brake_msg(1)))
      self.assertTrue(self._tx(self._send_brake_msg(0)))

      # the ramp can go straight to 0 too
      self.safety.set_controls_allowed(True)
      self._driver_gas_off()
      self.assertTrue(self._tx(self._send_brake_msg(100)))
      disallow(by_gas)
      self.assertTrue(self._tx(self._send_brake_msg(0)))
      self.assertFalse(self._tx(self._send_brake_msg(84)))

    # forwarding stock AEB still blocks the ramp
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(100)))
    self.safety.set_controls_allowed(False)
    self.safety.set_honda_fwd_brake(True)
    self.assertFalse(self._tx(self._send_brake_msg(68)))
    self.safety.set_honda_fwd_brake(False)
    self.assertTrue(self._tx(self._send_brake_msg(68)))

  def test_brake_release_grace_one_frame(self):
    # gas reaches the panda one tick before carState; a hold at the pre-override level may repeat once
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(121)))
    self._driver_gas_on()
    self.assertFalse(self.safety.get_longitudinal_allowed())
    self.assertTrue(self._tx(self._send_brake_msg(121)))
    self.assertFalse(self._tx(self._send_brake_msg(122)))
    self.assertTrue(self._tx(self._send_brake_msg(89)))

  def test_brake_over_max_blocked_while_grace_armed(self):
    # the release grace only waives the longitudinal-disallowed part of the check: a brake above
    # MAX_BRAKE is blocked while longitudinal is allowed, and the grace stays armed for the release
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(50)))
    self.assertTrue(self.safety.get_longitudinal_allowed())
    self.assertFalse(self._tx(self._send_brake_msg(self.MAX_BRAKE + 1)))
    self.assertTrue(self.safety.safety_a.state.honda_nidec_brake_release_grace)

  def test_brake_release_grace_unrestricted_one_frame(self):
    # panda drops longitudinal before carcontroller: one violating frame at any brake count may pass
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(50)))
    self._driver_gas_on()
    self.assertTrue(self.safety.get_controls_allowed())
    self.assertFalse(self.safety.get_longitudinal_allowed())
    self.assertTrue(self._tx(self._send_brake_msg(51)))
    self.assertFalse(self._tx(self._send_brake_msg(52)))
    self.assertTrue(self._tx(self._send_brake_msg(19)))
    # cancel/disengage: controls_allowed already false on panda (route 239 event 6 class)
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(50)))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self.safety.get_longitudinal_allowed())
    self.assertTrue(self._tx(self._send_brake_msg(51)))
    self.assertFalse(self._tx(self._send_brake_msg(52)))
    self.assertTrue(self._tx(self._send_brake_msg(19)))
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(30)))
    self._driver_gas_on()
    self.assertTrue(self._tx(self._send_brake_msg(29)))
    self.assertFalse(self._tx(self._send_brake_msg(31)))
    # grace never lifts the magnitude bound, and is not re-armed by the rejected frame
    self.safety.set_controls_allowed(True)
    self._driver_gas_off()
    self.assertTrue(self._tx(self._send_brake_msg(100)))
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self._send_brake_msg(self.MAX_BRAKE + 1)))
    self.assertTrue(self._tx(self._send_brake_msg(self.MAX_BRAKE)))
    self.assertFalse(self._tx(self._send_brake_msg(self.MAX_BRAKE)))
    # grace is armed by a pass while allowed, not by the ramp: 0 while disallowed does not re-arm
    self.assertTrue(self._tx(self._send_brake_msg(0)))
    self.assertFalse(self._tx(self._send_brake_msg(10)))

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

  def _driver_gas_on(self):
    self._rx(self._interceptor_user_gas(self.INTERCEPTOR_THRESHOLD + 1))

  def _driver_gas_off(self):
    self._rx(self._interceptor_user_gas(0))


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

  def _driver_gas_on(self):
    self._rx(self._interceptor_user_gas(self.INTERCEPTOR_THRESHOLD + 1))

  def _driver_gas_off(self):
    self._rx(self._interceptor_user_gas(0))

  def _acc_state_msg(self, main_on):
    values = {"MAIN_ON": main_on, "COUNTER": self.cnt_acc_state % 4}
    self.__class__.cnt_acc_state += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, values)

  def _button_msg(self, buttons, main_on=False, bus=None):
    bus = self.PT_BUS if bus is None else bus
    values = {"CRUISE_BUTTONS": buttons, "MAIN_ON": main_on, "COUNTER": self.cnt_button % 4}
    self.__class__.cnt_button += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)


class TestHondaNidecStockLongitudinalSafety(HondaPcmEnableBase, TestHondaNidecSafetyBase):
  TX_MSGS = [[0xE4, 0], [0x194, 0], [0x33D, 0], [0x1A6, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194, 0x33D)}

  def setUp(self):
    super().setUp()
    self.safety.set_current_safety_param_sp(HondaSafetyFlagsSP.STOCK_LONGITUDINAL)
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaNidec, 0)
    self.safety.init_tests()

  # Nidec doesn't disengage on falling edge of cruise. See comment in safety_honda.h
  def test_disable_control_allowed_from_cruise(self):
    pass

  def _send_brake_msg(self, brake, aeb_req=0, bus=0):
    pass

  def _rx_brake_msg(self, brake, aeb_req=0):
    pass

  def _send_acc_hud_msg(self, pcm_gas, pcm_speed):
    pass

  def test_acc_hud_safety_check(self):
    pass

  def test_acc_hud_gas_pressed_passthrough(self):
    pass

  def test_fwd_hook(self):
    pass

  def test_honda_fwd_brake_latching(self):
    pass

  def test_brake_safety_check(self):
    pass

  def test_brake_release_ramp_when_longitudinal_not_allowed(self):
    pass

  def test_brake_release_grace_one_frame(self):
    pass

  def test_brake_release_grace_unrestricted_one_frame(self):
    pass

  def test_brake_over_max_blocked_while_grace_armed(self):
    pass

  def test_stock_brake_command_forwarded(self):
    # factory longitudinal: the camera's BRAKE_COMMAND drives the car, forward it whether or not controls are allowed
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      self.assertFalse(self.safety.safety_a.state.honda_fwd_brake)
      self.assertEqual(0, self.safety.safety_fwd_hook(2, 0x1FA))

  def test_block_aeb(self):
    pass


class TestHondaNidecPcmRlxBridgeSafety(TestHondaNidecPcmAltSafety):
  """
    Covers the Honda Nidec safety mode for the RLX steer-bus bridge: a bridge panda relays the stock
    camera's LKAS_HUD onto the powertrain bus, so 0x33D on bus 0 is a checked RX message rather than
    a relay malfunction
  """
  DBC = "acura_rlx_2017_can_generated"
  SAFETY_PARAM = HondaSafetyFlags.NIDEC_ALT | HondaSafetyFlags.RLX_STEER_BRIDGE

  TX_MSGS = [[0xE4, 0], [0x194, 0], [0x1FA, 0], [0x30C, 0], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x30C]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x194, 0x30C)}

  BRAKE_SIG = "COMPUTER_BRAKE_HYBRID"
  cnt_lkas_hud = 0

  def setUp(self):
    super().setUp()
    self.safety.set_current_safety_param_sp(HondaSafetyFlagsSP.NIDEC_HYBRID)
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaNidec, self.SAFETY_PARAM)
    self.safety.init_tests()

  def _send_brake_msg(self, brake, aeb_req=0, bus=0):
    values = {"COMPUTER_BRAKE_HYBRID": brake, "AEB_REQ_1": aeb_req}
    return self.packer.make_can_msg_safety("BRAKE_COMMAND", bus, values)

  def _lkas_hud_msg(self, lkas_problem=False, bus=0):
    values = {"LKAS_PROBLEM": lkas_problem, "COUNTER": self.cnt_lkas_hud % 4}
    self.__class__.cnt_lkas_hud += 1
    return self.packer.make_can_msg_safety("LKAS_HUD", bus, values)

  def test_spam_cancel_safety_check(self):
    # the bridge's allow-list has no SCM_BUTTONS: 0x1A6 is blocked in every state
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      for btn in (Btn.NONE, Btn.CANCEL, Btn.RESUME):
        self.assertFalse(self._tx(self._scm_buttons_1a6_msg(btn)), f"{controls_allowed=} {btn=}")

  def test_steer_safety_check(self):
    # the RLX's 4 byte STEERING_CONTROL only has a 12 bit torque field
    self.safety.set_controls_allowed(0)
    self.assertTrue(self._tx(self._send_steer_msg(0x0000)))
    self.assertFalse(self._tx(self._send_steer_msg(0x0100)))

  def test_fwd_hook(self):
    # normal operation, not forwarding AEB. LKAS_HUD is no longer statically blocked
    self.FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x30C, 0x1FA]}
    self.safety.set_honda_fwd_brake(False)
    HondaBase.test_fwd_hook(self)

    # forwarding AEB brake signal
    self.FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x194, 0x30C]}
    self.safety.set_honda_fwd_brake(True)
    HondaBase.test_fwd_hook(self)

  def test_lkas_hud_rx_check(self):
    # the bridged stock camera LKAS_HUD is expected on the powertrain bus and never a relay malfunction
    self.safety.set_controls_allowed(True)
    for lkas_problem in (False, True):
      self.assertTrue(self._rx(self._lkas_hud_msg(lkas_problem)))
    self.assertFalse(self.safety.get_relay_malfunction())
    self.assertTrue(self.safety.get_controls_allowed())

    # a bad checksum is rejected and disengages
    msg = self._lkas_hud_msg()
    msg[0].data[4] ^= 0x1
    self.assertFalse(self._rx(msg))
    self.assertFalse(self.safety.get_controls_allowed())

    # so are repeated counter skips
    for i in range(MAX_WRONG_COUNTERS + 1):
      self.__class__.cnt_lkas_hud += 1
      if i < MAX_WRONG_COUNTERS:
        self.safety.set_controls_allowed(True)
        self._rx(self._lkas_hud_msg())
      else:
        self.assertFalse(self._rx(self._lkas_hud_msg()))
        self.assertFalse(self.safety.get_controls_allowed())

    # recover with good messages
    for _ in range(2):
      self._rx(self._lkas_hud_msg())
    self.assertTrue(self._rx(self._lkas_hud_msg()))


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

    # the radar disable requests are only allowed on CAN FD
    ext_diag = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x02\x10\x03\x00\x00\x00\x00\x00")
    self.assertFalse(self._tx(ext_diag))
    comm_control_disable = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\x28\x83\x03\x00\x00\x00\x00")
    self.assertFalse(self._tx(comm_control_disable))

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

  TX_MSGS = [[0xE4, 0], [0x296, 2], [0x33D, 0], [0x6CD5554, 0], [0xF31AA54, 0], [0x6CD5557, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D, 0x6CD5554, 0xF31AA54, 0x6CD5557]}
  # STEERING_CONTROL, LANE_PATH, LKAS_HUD_2, HUD_OBJECTS
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D, 0x6CD5554, 0xF31AA54, 0x6CD5557)}

  def test_buttons_fwd(self):
    # SCM_BUTTONS (0x296) forwards to the camera unless OP's replacement button stream is flowing
    # (engaged + a recent OP SCM_BUTTONS tx on the camera bus). The camera needs the message content
    # beyond the buttons, so the block fails safe back to forwarding when OP stops sending (e.g. it
    # refuses to engage even though the panda's button state machine allowed controls).
    self.safety.set_controls_allowed(False)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

    # engaged but OP not sending buttons: keep forwarding
    self.safety.set_controls_allowed(True)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

    # OP button stream flowing: block the stock buttons
    self.assertTrue(self._tx(self._button_msg(Btn.NONE, bus=2)))
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

    # never blocked while disengaged
    self.safety.set_controls_allowed(False)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
    self.safety.set_controls_allowed(True)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

    # freshness decays after 10 stock button frames without an OP tx
    for _ in range(10):
      self._rx(self._button_msg(Btn.NONE, main_on=True))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

  def test_buttons_copy_not_on_radarless(self):
    # the LKAS filter is CAN FD only: radarless keeps the engaged-only takeover, and keeps no stock frames
    self._rx(self._button_msg(Btn.NONE))
    self._rx(self._button_msg(Btn.NONE))
    self.assertFalse(self.safety.safety_a.state.honda_stock_buttons_valid)
    self.safety.set_controls_allowed(False)
    self.assertFalse(self._tx(self._button_msg(Btn.NONE, bus=2)))
    # a disengaged cancel still keeps the radarless stream fresh, as before
    self.assertTrue(self._tx(self._button_msg(Btn.CANCEL, bus=2)))
    self.assertEqual(10, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))


class HondaNoEngineDataMsgBase(HondaBase):
  """
    Radarless Bosch without ENGINE_DATA (Integra): vehicle_moving comes from the ABS_SENSOR wheel counts
  """

  # ABS_SENSOR values increase with movement. Change in sum of units per message approximates units of XMISSION_SPEED.
  def _speed_msg(self, speed):
    self._abs_tick = getattr(self, '_abs_tick', 0) + speed
    values = {
      "ABS_SENSOR_FL": (self._abs_tick // 4) % 256,
      "ABS_SENSOR_FR": (self._abs_tick // 4) % 256,
      "ABS_SENSOR_RL": (self._abs_tick // 4) % 256,
      "ABS_SENSOR_RR": ((self._abs_tick // 4) + (self._abs_tick % 4)) % 256,
    }
    return self.packer.make_can_msg_safety("ABS_SENSOR", self.PT_BUS, values)

  def test_vehicle_moving(self):
    # this config has no ENGINE_DATA: vehicle_moving comes from ABS_SENSOR wheel counts changing between
    # frames, so the XMISSION_SPEED byte-resolution speeds of the common test don't apply here
    for speed in (1, 4):  # one wheel's count changes / all four change
      self._rx(self._speed_msg(0))
      self._rx(self._speed_msg(0))  # unchanged counts: stationary
      self._rx(self._user_brake_msg(1))
      self.safety.set_controls_allowed(1)
      self._rx(self._user_brake_msg(1))
      self.assertTrue(self.safety.get_controls_allowed())  # a held brake while stopped doesn't disengage
      self._rx(self._speed_msg(speed))
      self._rx(self._user_brake_msg(1))
      self.assertFalse(self.safety.get_controls_allowed())

  def _abs_msg(self, fl, fr, rl, rr, counter):
    values = {"ABS_SENSOR_FL": fl, "ABS_SENSOR_FR": fr, "ABS_SENSOR_RL": rl, "ABS_SENSOR_RR": rr, "COUNTER": counter}
    return self.packer.make_can_msg_safety("ABS_SENSOR", self.PT_BUS, values)

  def test_abs_sensor_each_wheel(self):
    # any one wheel's count changing means moving, no change means stopped, and a repeated frame
    # (same counts and same COUNTER) is ignored
    counts = [10, 20, 30, 40]
    for wheel in range(4):
      self._rx(self._abs_msg(*counts, counter=0))
      self._rx(self._abs_msg(*counts, counter=1))
      self.assertFalse(self.safety.get_vehicle_moving(), f"{wheel=}")
      counts[wheel] += 1
      self._rx(self._abs_msg(*counts, counter=2))
      self.assertTrue(self.safety.get_vehicle_moving(), f"{wheel=}")
      self._rx(self._abs_msg(*counts, counter=2))
      self.assertTrue(self.safety.get_vehicle_moving(), f"{wheel=}")
      self._rx(self._abs_msg(*counts, counter=3))
      self.assertFalse(self.safety.get_vehicle_moving(), f"{wheel=}")
      # changed counts with the same COUNTER (frames lost in a multiple of 4) aren't a repeat: moving
      counts[wheel] += 1
      self._rx(self._abs_msg(*counts, counter=3))
      self.assertTrue(self.safety.get_vehicle_moving(), f"{wheel=}")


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
class TestHondaBoschRadarlessNoEngineDataMsgSafety(HondaNoEngineDataMsgBase, HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal and no engine_data message (Integra)
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.NO_ENGINE_DATA_MSG


class TestHondaBoschRadarlessNoEngineDataMsgAltBrakeSafety(HondaNoEngineDataMsgBase, HondaPcmEnableBase, TestHondaBoschRadarlessSafetyBase,
                                                           TestHondaBoschAltBrakeSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with stock longitudinal, no engine_data message and the alternate
    brake message. The alternate brake is detected at runtime (0x1BE on the powertrain bus), so it can combine with
    the no-engine-data checks and the brake pedal must still be seen
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.NO_ENGINE_DATA_MSG | HondaSafetyFlags.ALT_BRAKE


class TestHondaBoschRadarlessLongSafety(common.LongitudinalAccelSafetyTest, HondaButtonEnableBase,
                                        TestHondaBoschRadarlessSafetyBase):
  """
    Covers the Honda Bosch Radarless safety mode with longitudinal control
  """
  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.BOSCH_LONG

  TX_MSGS = [[0xE4, 0], [0x33D, 0], [0x1C8, 0], [0x30C, 0], [0x296, 2], [0x6CD5554, 0], [0xF31AA54, 0], [0x6CD5557, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D, 0x1C8, 0x30C, 0x6CD5554, 0xF31AA54, 0x6CD5557]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x1C8, 0x30C, 0x33D, 0x6CD5554, 0xF31AA54, 0x6CD5557)}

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


class TestHondaBoschRadarlessLongNoEngineDataMsgSafety(HondaNoEngineDataMsgBase, TestHondaBoschRadarlessLongSafety):
  """
    Covers the Honda Bosch Radarless safety mode with longitudinal control and no engine_data message
  """

  SAFETY_PARAM = HondaSafetyFlags.RADARLESS | HondaSafetyFlags.BOSCH_LONG | HondaSafetyFlags.NO_ENGINE_DATA_MSG


class TestHondaBoschCANFDSafetyBase(TestHondaBoschSafetyBase):
  """Base class for CANFD Honda Bosch"""
  DBC = "honda_common_canfd_generated"

  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  TX_MSGS = [[0xE4, 0], [0x296, 0], [0x296, 2], [0x33D, 0]]
  FWD_BLACKLISTED_ADDRS = {2: [0xE4, 0x33D]}
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x33D)}

  # LKAS filter: OP sends the camera a copy of the driver's SCM_BUTTONS with any LKAS press left out, engaged or
  # not. While not engaged, only an exact copy of one of the car's last two frames is allowed (besides cancel)

  cnt_scm_buttons = 0

  def _scm_buttons_msg(self, buttons=Btn.NONE, setting=0, ambient=130, ones=1, bus=0):
    values = {"CRUISE_BUTTONS": buttons, "CRUISE_SETTING": setting, "AMBIENT_LIGHT_MAYBE": ambient, "ONES_BOH": ones}
    if bus == self.PT_BUS:
      # the car's frames keep their own counter sequence, whatever OP sends in between
      values["COUNTER"] = self.__class__.cnt_scm_buttons % 4
      self.__class__.cnt_scm_buttons += 1
    return self.packer.make_can_msg_safety("SCM_BUTTONS", bus, values)

  def _tx_copy(self, **values):
    # a frame from OP to the camera while not engaged
    self.safety.set_controls_allowed(False)
    return self._tx(self._scm_buttons_msg(bus=2, **values))

  def test_buttons_fwd(self):
    # SCM_BUTTONS (0x296) forwards to the camera unless OP's replacement button stream is flowing, engaged or not
    # (the LKAS filter); see the radarless variant of this test for the engaged-only takeover
    self.safety.set_controls_allowed(True)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

    self.assertTrue(self._tx(self._button_msg(Btn.NONE, bus=2)))
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

    # still blocked once disengaged, while the stream is fresh
    self.safety.set_controls_allowed(False)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

    # each stock SCM_BUTTONS from the car ages OP's stream by one: still blocked on the last tick, forwarded after it
    for _ in range(9):
      self._rx(self._button_msg(Btn.NONE, main_on=True))
    self.assertEqual(1, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self._rx(self._button_msg(Btn.NONE, main_on=True))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))

    # a copy while not engaged starts the block again, with main cruise off too
    self._rx(self._acc_state_msg(False))
    self._rx(self._scm_buttons_msg())
    self.assertTrue(self._tx_copy())
    self.assertEqual(10, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))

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
    # the buttons rx check also accepts Nidec's 0x1A6 SCM_BUTTONS (8 bytes): such a frame is never kept for the copy
    ilx_packer = common.CANPackerSafety("acura_ilx_2016_can_generated")
    self.assertTrue(self._rx(ilx_packer.make_can_msg_safety("SCM_BUTTONS", self.PT_BUS, {"CRUISE_BUTTONS": Btn.NONE})))
    self.assertFalse(self.safety.safety_a.state.honda_stock_buttons_valid)
    self.assertFalse(self._tx_copy(ambient=0, ones=0))

  def test_buttons_copy_needs_stock_frame(self):
    # before a frame from the car has been seen (e.g. after a mode change), nothing is a copy: only cancel
    self.assertFalse(self._tx_copy())
    self.assertFalse(self._tx_copy(ambient=0, ones=0))
    self.assertTrue(self._tx_copy(buttons=Btn.CANCEL))
    self.assertEqual(0, self.safety.safety_a.state.honda_op_buttons_fresh)

  def test_buttons_copy_tx(self):
    # an exact copy of what the driver is pressing is allowed; anything else isn't
    for buttons in (Btn.NONE, Btn.MAIN, Btn.CANCEL, Btn.SET, Btn.RESUME, 5, 6, 7):
      for setting in (0, 2, 3):
        for ambient in (0, 127, 130, 255):
          with self.subTest(buttons=buttons, setting=setting, ambient=ambient):
            self._reset_safety_hooks()
            self._rx(self._scm_buttons_msg(buttons, setting, ambient))
            self._rx(self._scm_buttons_msg(buttons, setting, ambient))
            self.assertTrue(self._tx_copy(buttons=buttons, setting=setting, ambient=ambient))
            for other in range(8):
              if other not in (buttons, Btn.CANCEL):
                self.assertFalse(self._tx_copy(buttons=other, setting=setting, ambient=ambient))
            for other in range(4):
              if other != setting:
                self.assertEqual(buttons == Btn.CANCEL, self._tx_copy(buttons=buttons, setting=other, ambient=ambient))
            for other in (ambient ^ 0x01, ambient ^ 0x80):
              self.assertEqual(buttons == Btn.CANCEL, self._tx_copy(buttons=buttons, setting=setting, ambient=other))
            self.assertEqual(buttons == Btn.CANCEL, self._tx_copy(buttons=buttons, setting=setting, ambient=ambient, ones=0))

  def test_buttons_copy_lkas_left_out(self):
    # the driver's LKAS press (CRUISE_SETTING 1) is the one thing a copy leaves out; OP never sends it while not engaged
    for buttons in (Btn.NONE, Btn.SET):
      self._reset_safety_hooks()
      self._rx(self._scm_buttons_msg(buttons, setting=1))
      self.assertTrue(self._tx_copy(buttons=buttons, setting=0))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=1))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=2))
      self.assertFalse(self._tx_copy(buttons=buttons, setting=3))
    # not pressed by the driver: LKAS in a copy is refused too
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg())
    self.assertFalse(self._tx_copy(setting=1))
    # engaged: any button frame, including the LKAS-button takeover's presses that turn stock LKAS off
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._scm_buttons_msg(setting=1, bus=2)))

  def test_buttons_copy_trails_by_one(self):
    # OP's copy can trail the car by one frame: a copy of the previous frame is allowed, one from two frames back isn't
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg(Btn.SET))
    self.assertTrue(self._tx_copy(buttons=Btn.SET))
    self.assertTrue(self._tx_copy())
    self._rx(self._scm_buttons_msg(ambient=131))
    self.assertTrue(self._tx_copy(ambient=131))
    self.assertTrue(self._tx_copy(buttons=Btn.SET))
    self.assertFalse(self._tx_copy())
    self._rx(self._scm_buttons_msg(ambient=131))
    self.assertTrue(self._tx_copy(ambient=131))
    self.assertFalse(self._tx_copy(buttons=Btn.SET))

  def test_buttons_copy_unnamed_bits(self):
    # bits no signal covers: the car's are 0, and a copy must leave them 0. Changing any other bit of a copy (but
    # COUNTER and CHECKSUM, byte 3 bits 5-0) makes it no longer a copy
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg())
    msg = self._scm_buttons_msg(bus=2)  # keep the packet alive while reading its data
    dat = bytes(msg[0].data)[:4]
    self.safety.set_controls_allowed(False)
    self.assertTrue(self._tx(libsafety_py.make_CANPacket(0x296, 2, dat)))
    for byte in range(4):
      for bit in range(8):
        noisy = bytearray(dat)
        noisy[byte] ^= 1 << bit
        counter_or_checksum = byte == 3 and bit < 6
        bare_cancel = (noisy[0] >> 5) == Btn.CANCEL  # not a copy, but cancel is allowed anyway
        self.assertEqual(counter_or_checksum or bare_cancel, self._tx(libsafety_py.make_CANPacket(0x296, 2, bytes(noisy))),
                         f"{byte=} {bit=}")

  def test_buttons_copy_freshness(self):
    self._rx(self._scm_buttons_msg())
    self._rx(self._scm_buttons_msg())
    # not engaged: a bare cancel is still allowed, but only a copy keeps the stock buttons blocked
    self.assertTrue(self._tx_copy(buttons=Btn.CANCEL))
    self.assertEqual(0, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
    self.assertFalse(self._tx_copy(buttons=Btn.SET))
    self.assertEqual(0, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertTrue(self._tx_copy())
    self.assertEqual(10, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    # a copy to the car side (bus 0) is a different message: not allowed as a copy, and no top-up
    self._rx(self._scm_buttons_msg())
    self.assertFalse(self._tx(self._scm_buttons_msg(bus=0)))
    self.assertEqual(9, self.safety.safety_a.state.honda_op_buttons_fresh)
    # OP stuck on a stale copy: once the driver's frames change, it's refused and the block runs out
    self._rx(self._scm_buttons_msg(ambient=10))
    self._rx(self._scm_buttons_msg(ambient=10))
    for _ in range(6):
      self.assertFalse(self._tx_copy())
      self._rx(self._scm_buttons_msg(ambient=10))
    self.assertEqual(1, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self._rx(self._scm_buttons_msg(ambient=10))
    self.assertEqual(0, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x296))
    # engaged: any frame to the camera keeps the block going, as before the LKAS filter
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._scm_buttons_msg(Btn.SET, ambient=1, bus=2)))
    self.assertEqual(10, self.safety.safety_a.state.honda_op_buttons_fresh)

  def test_buttons_takeover_scope(self):
    # with OP's button stream fresh, only SCM_BUTTONS from the car (bus 0) is blocked: other
    # messages from the car, and anything from the camera, keep forwarding
    self.safety.set_controls_allowed(True)
    self.assertTrue(self._tx(self._button_msg(Btn.NONE, bus=2)))
    self.assertEqual(10, self.safety.safety_a.state.honda_op_buttons_fresh)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x296))
    self.assertEqual(2, self.safety.safety_fwd_hook(0, 0x1A6))
    self.assertEqual(0, self.safety.safety_fwd_hook(2, 0x296))

  def test_radar_diag_response_fwd(self):
    # the radar's UDS responses (0x18DAF1B0) never forward to the camera: the radar disable handshake
    # happens after the relay is open on CAN FD
    self.safety.set_controls_allowed(False)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x18DAF1B0))
    self.safety.set_controls_allowed(True)
    self.assertEqual(-1, self.safety.safety_fwd_hook(0, 0x18DAF1B0))

  def test_buttons_tx_camera_bus(self):
    # Buttons to the camera (bus 2): cancel-only while disengaged, any button while engaged
    # (OP takes over SCM_BUTTONS towards the camera when engaged)
    self.safety.set_controls_allowed(0)
    self.assertTrue(self._tx(self._button_msg(Btn.CANCEL, bus=2)))
    self.assertFalse(self._tx(self._button_msg(Btn.RESUME, bus=2)))
    self.assertFalse(self._tx(self._button_msg(Btn.SET, bus=2)))
    self.safety.set_controls_allowed(1)
    self.assertTrue(self._tx(self._button_msg(Btn.NONE, bus=2)))
    self.assertTrue(self._tx(self._button_msg(Btn.RESUME, bus=2)))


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


class TestHondaBoschCANFDLongSafety(TestHondaBoschLongSafety, TestHondaBoschCANFDSafetyBase):
  """
    Covers the Honda Bosch CANFD safety mode with longitudinal control
  """

  DBC = "honda_common_canfd_generated"
  PT_BUS = 0
  STEER_BUS = 0
  BUTTONS_BUS = 0

  # radar look-alikes (RADAR_HUD_CANFD, LANE_PATH_B, HUD_OBJECTS_B, RADAR_LEAD2, RADAR_LEAD, BOSCH_SUPPLEMENTAL_CANFD)
  # go to both the powertrain and the camera bus
  RADAR_LOOKALIKES = [0x310, 0x6CD5558, 0x6CD5559, 0xF31AA52, 0xF31AA5C, 0x1A45AA4E]
  TX_MSGS = [[0xE4, 0], [0x1DF, 0], [0x1EF, 0], [0x30C, 0], [0x33D, 0], [0x296, 2], [0x18DAB0F1, 0],
             *[[addr, bus] for addr in RADAR_LOOKALIKES for bus in (0, 2)]]
  # LANE_PATH_B and RADAR_LEAD are relay-checked on both buses: the radar's own copies stay off the camera bus
  FWD_BLACKLISTED_ADDRS = {0: [0x6CD5558, 0xF31AA5C], 2: [0xE4, 0x1DF, 0x33D, 0x6CD5558, 0xF31AA5C]}
  # STEERING_CONTROL / ACC_CONTROL / LKAS_HUD, and the relay-checked radar look-alikes on either bus
  RELAY_MALFUNCTION_ADDRS = {0: (0xE4, 0x1DF, 0x33D, 0x6CD5558, 0xF31AA5C), 2: (0x6CD5558, 0xF31AA5C)}

  SAFETY_PARAM = HondaSafetyFlags.BOSCH_CANFD | HondaSafetyFlags.BOSCH_LONG

  def test_diagnostics(self):
    # CAN FD silences the radar from CarController after the relay opens, so exactly the extended
    # diagnostic session and the suppressed-response CommunicationControl disable are allowed too
    tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x02\x3E\x80\x00\x00\x00\x00\x00")
    self.assertTrue(self._tx(tester_present))
    ext_diag = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x02\x10\x03\x00\x00\x00\x00\x00")
    self.assertTrue(self._tx(ext_diag))
    comm_control_disable = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\x28\x83\x03\x00\x00\x00\x00")
    self.assertTrue(self._tx(comm_control_disable))

    # anything else stays blocked, including re-enabling the radar and non-zero trailing bytes
    comm_control_enable = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\x28\x80\x03\x00\x00\x00\x00")
    self.assertFalse(self._tx(comm_control_enable))
    not_tester_present = libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, b"\x03\xAA\xAA\x00\x00\x00\x00\x00")
    self.assertFalse(self._tx(not_tester_present))
    # every byte after the 4-byte command must be zero, checked one byte at a time
    for i in range(4, 8):
      data = bytearray(b"\x02\x10\x03\x00\x00\x00\x00\x00")
      data[i] = 0x01
      self.assertFalse(self._tx(libsafety_py.make_CANPacket(0x18DAB0F1, self.PT_BUS, bytes(data))), f"byte {i}")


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
