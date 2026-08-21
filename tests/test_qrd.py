from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantum_readiness.qrd import compute_qrd

def test_entry_stop(): assert compute_qrd(["FAIL"]+["NOT_REACHED"]*6)==-1
def test_deep_route(): assert compute_qrd(["PASS","PASS","PASS","FAIL"]+["NOT_REACHED"]*3)==2
def test_full_route(): assert compute_qrd(["PASS"]*7)==6
