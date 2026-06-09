from pathlib import Path
import sys


TOPIC_ROOT = Path(__file__).resolve().parents[1]
OPERATOR_ROOT = TOPIC_ROOT.parent
sys.path.insert(0, str(OPERATOR_ROOT))

from _shared.operator_figures import generate_topic


generate_topic(
    "transformer-core-operators",
    TOPIC_ROOT / "images" / "transformer-core-operators",
)
