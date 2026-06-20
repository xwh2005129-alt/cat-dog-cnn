from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

KAGGLE_DIR = ROOT_DIR / "data" / "kaggle猫狗大战" / "kaggle"
MANAGE_DATA_DIR = ROOT_DIR / "data" / "manage_data"
MODEL_DIR = ROOT_DIR / "model"
MODEL_BEST = MODEL_DIR / "model_best.pth"
