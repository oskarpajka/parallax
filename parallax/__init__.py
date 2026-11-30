"""parallax: 3D reconstruction of real places from multiple public webcams."""
import numpy as np

# NumPy compatibility: the tests and module arithmetic follow NumPy 1.x value-based
# promotion (e.g. uint8 frames + a signed integer drift offset must promote, not raise
# NEP 50's "Python integer out of bounds for uint8" OverflowError).  NumPy 2.0/2.1 can
# restore those semantics via the legacy promotion state; 2.2+ removed the switch, so
# requirements.txt pins numpy to the last version that has it.
if hasattr(np, "_set_promotion_state"):
    np._set_promotion_state("legacy")
