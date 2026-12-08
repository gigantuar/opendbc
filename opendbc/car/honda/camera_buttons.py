from opendbc.can import CANPacker
from opendbc.car.honda import hondacan
from opendbc.car.honda.values import CruiseSettings

SEND_STEP = 4                  # a copy every 40 ms, the rate of the car's own SCM_BUTTONS
LKAS_PRESS_COPIES = 3          # copies in a row that carry an LKAS press of openpilot's own
LKAS_PRESS_RETRY_FRAMES = 500  # control frames from one press to the next try


class CameraButtons:
  """
  CAN FD Hondas: the camera gets the steering wheel buttons from openpilot instead of from the car.

  The camera reads the buttons from the car's SCM_BUTTONS, and the LKAS button switches its own lane keeping on and off.
  openpilot sends the camera a copy of every SCM_BUTTONS with an LKAS press left out, so the camera's lane keeping stays
  off whatever the driver presses, and the LKAS button is left to openpilot. The panda blocks the car's own frames from
  the camera for as long as these copies arrive, and lets nothing but such copies through.

  If the camera's lane keeping is on anyway (switched on before openpilot started), openpilot presses the LKAS button
  itself, on the camera's side only. It does so once it is engaged, because the panda allows that press only then.
  """

  def __init__(self, dbc_name, CAN):
    self.packer = CANPacker(dbc_name)  # a packer of its own, so the frames sent to the car don't interrupt the copies' counter
    self.CAN = CAN
    self.lkas_presses_left = 0
    self.last_lkas_press_frame = 0

  def update(self, frame, CS, engaged):
    if not engaged:
      self.lkas_presses_left = 0  # a press cut short by a disengagement is dropped, not finished at the next engagement

    # nothing to copy before the car's first frame, or once its frames have stopped
    if frame % SEND_STEP != 0 or not CS.scm_buttons_fresh:
      return []

    cruise_setting = 0 if CS.cruise_setting == CruiseSettings.LKAS else CS.cruise_setting
    if engaged:
      if self.lkas_presses_left == 0 and CS.lkas_hud["LKAS_READY"] and frame >= self.last_lkas_press_frame + LKAS_PRESS_RETRY_FRAMES:
        self.lkas_presses_left = LKAS_PRESS_COPIES
      if self.lkas_presses_left > 0:
        self.lkas_presses_left -= 1
        self.last_lkas_press_frame = frame
        cruise_setting = CruiseSettings.LKAS

    return [hondacan.create_camera_buttons(self.packer, self.CAN, CS.cruise_buttons, cruise_setting, CS.scm_ambient_light, CS.scm_ones_boh)]
