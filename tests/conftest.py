"""Keep the libraries from writing to the user's folders or installing."""

import os
import tempfile

_ultralytics_settings = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)

os.environ["IS_TESTING"] = "True"
os.environ["YOLO_CONFIG_DIR"] = _ultralytics_settings.name
# Ultralytics otherwise runs pip install when an image does not open.
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ["MPLBACKEND"] = "Agg"
