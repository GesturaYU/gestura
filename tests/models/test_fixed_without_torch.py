"""The threshold model of gestura.models.fixed needs no torch (requirements.txt only)."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

# A new interpreter in which torch cannot be imported, whether it is installed or not.
CODE = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["torch"] = None
from gestura.models.fixed import make_recognizer
print(type(make_recognizer("threshold", 50.0, seed=4)).__name__)
try:
    make_recognizer("threshold", 50.0, seed=2**63)
except ValueError as e:
    print(e)
"""


def test_the_threshold_model_is_made_and_its_seed_checked_without_torch():
    done = subprocess.run([sys.executable, "-c", CODE, str(SRC)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    name, error = done.stdout.splitlines()
    assert name == "ThresholdRecognizer"
    assert "seed" in error
