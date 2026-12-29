"""Local data only. No reference coordinates or data paths are shipped."""
import os
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def config():
    path = Path(os.environ.get("DSA_CASE", ROOT/"private"/"case.json"))
    return json.loads(path.read_text()) if path.is_file() else {}
def require_field(name):
    value = config().get(name)
    if value is None:
        raise ValueError("This case-specific stage requires "+name+" in private/case.json or DSA_CASE")
    return value
INPUT = os.environ.get("DSA_INPUT", config().get("input", ""))
