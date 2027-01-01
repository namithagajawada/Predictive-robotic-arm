"""Final model trained on ALL recorded webcam rounds (data/live/) with 'wait' targets (scripts/improve_cv.py): curl10a features, 3D-rotation
augmentation, and undecided targets until the gesture is physically visible. -> models/rps_gru_live.keras  (+ web/model.json if --web)
Previous model: models/rps_gru_live_71rounds_v1.keras. Accuracy: scripts/improve_cv.py + scripts/improve_score.py.
Retrain whenever you record more rounds:  .venv/bin/python scripts/train_live_final.py --web"""
import sys, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from improve_cv import load, train, BASE

if __name__ == "__main__":
    R = load(); m = train(R, "full:wait:curl10a", 0); m.save(BASE / "models" / "rps_gru_live.keras")
    print(f"trained on {len(R)} live rounds ({np.bincount([r['y'] for r in R])} R/P/S); saved models/rps_gru_live.keras")
    if "--web" in sys.argv: subprocess.run([sys.executable, str(BASE / "scripts" / "export_web_model.py"), str(BASE / "models" / "rps_gru_live.keras"), "curl10a"], check=True)
