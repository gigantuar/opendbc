"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from enum import StrEnum

from opendbc.car import Bus, structs
from opendbc.can.parser import CANParser
from opendbc.car.common.conversions import Conversions as CV
from opendbc.sunnypilot.car.honda.values_ext import HondaFlagsSP

# CAMERA_MESSAGES.SPEED_LIMIT_SIGN holds the sign's type in its top three bits and the limit as a number of steps in the
# other five. US-style signs count in steps of 5 up to 120, the others in steps of 10 up to 160. The unit is the one the
# dash is set to.
SIGN_TYPE_NO_SIGN = 1
SIGN_TYPES_STEPS_OF_5 = (3, 6)  # USA, North America


def speed_limit_from_sign(sign: int, is_metric: bool) -> float:
  sign_type, steps = sign >> 5, sign & 0x1F
  step, max_steps = (5, 24) if sign_type in SIGN_TYPES_STEPS_OF_5 else (10, 16)
  if sign_type == SIGN_TYPE_NO_SIGN or not 1 <= steps <= max_steps:
    return 0.0
  return steps * step * (CV.KPH_TO_MS if is_metric else CV.MPH_TO_MS)


class CarStateExt:
  is_metric: bool  # set by the Honda CarState this is mixed into

  def __init__(self, CP, CP_SP):
    self.CP = CP
    self.CP_SP = CP_SP

  def update_ext(self, ret: structs.CarState, ret_sp: structs.CarStateSP, can_parsers: dict[StrEnum, CANParser]) -> None:
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]

    if self.CP_SP.flags & HondaFlagsSP.HAS_CAMERA_MESSAGES:
      ret_sp.speedLimit = speed_limit_from_sign(int(cp_cam.vl["CAMERA_MESSAGES"]["SPEED_LIMIT_SIGN"]), self.is_metric)

    if self.CP_SP.flags & HondaFlagsSP.NIDEC_HYBRID:
      ret.accFaulted = bool(cp.vl["HYBRID_BRAKE_ERROR"]["BRAKE_ERROR_1"] or cp.vl["HYBRID_BRAKE_ERROR"]["BRAKE_ERROR_2"])
      ret.stockAeb = bool(cp_cam.vl["BRAKE_COMMAND"]["AEB_REQ_1"] and cp_cam.vl["BRAKE_COMMAND"]["COMPUTER_BRAKE_HYBRID"] > 1e-5)

    if self.CP_SP.flags & HondaFlagsSP.HYBRID_ALT_BRAKEHOLD:
      ret.brakeHoldActive = cp.vl["BRAKE_HOLD_HYBRID_ALT"]["BRAKE_HOLD_ACTIVE"] == 1
      ret.blockPcmEnable = ret.brakeHoldActive and not self.CP_SP.enableGasInterceptor

    if self.CP_SP.enableGasInterceptor:
      # Same threshold as panda, equivalent to 1e-5 with previous DBC scaling
      gas = (cp.vl["GAS_SENSOR"]["INTERCEPTOR_GAS"] + cp.vl["GAS_SENSOR"]["INTERCEPTOR_GAS2"]) // 2
      ret.gasPressed = gas > 492
