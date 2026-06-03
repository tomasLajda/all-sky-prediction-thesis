"""TFLite runtime loader with tflite_runtime fallback.

Import Interpreter from here instead of repeating the try/except in every script.
Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

try:
    from tensorflow.lite.python.interpreter import Interpreter
except ImportError:
    from tflite_runtime.interpreter import Interpreter
