import shutil

import pytest

from core import measure
from core import settings


def test_pins_pass_on_real_files():
    measure.check_pins()


def test_pins_raise_on_changed_byte(tmp_path):
    src = settings.ROOT / "vendors/describe_clip.py"
    copy = tmp_path / "describe_clip.py"
    shutil.copy(src, copy)
    measure.check_pins({copy: settings.PINS[src]})
    raw = bytearray(copy.read_bytes())
    raw[100] ^= 1
    copy.write_bytes(bytes(raw))
    with pytest.raises(measure.PinError, match="describe_clip.py"):
        measure.check_pins({copy: settings.PINS[src]})


def test_pins_raise_on_missing_file(tmp_path):
    with pytest.raises(measure.PinError, match="missing"):
        measure.check_pins({tmp_path / "nope.py": "0" * 64})
