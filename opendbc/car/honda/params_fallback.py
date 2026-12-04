"""Stand-in for openpilot's settings store, used only when opendbc runs without openpilot.

On a device, opendbc runs inside openpilot and the Honda car code uses the real store
(openpilot.common.params). opendbc's own tests and CI run without openpilot installed. There,
every saved value reads as unset, so the car code uses its built-in defaults, and the learned
values it writes go to a throwaway temporary directory.

carcontroller.py only falls back to this when the openpilot package itself is missing. Any other
import failure (for example a broken settings library on a device) is raised, not hidden.
"""
import os
import tempfile


class Params:
  _dir: str | None = None

  def get(self, key, *args, **kwargs):
    return None

  def check_key(self, key):
    return True

  def get_param_path(self, key=""):
    if Params._dir is None:
      Params._dir = tempfile.mkdtemp(prefix="honda_params_fallback_")
    return os.path.join(Params._dir, key)
