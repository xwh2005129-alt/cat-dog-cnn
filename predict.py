import sys

import torch
from torch.utils.data import DataLoader

from paths import MANAGE_DATA_DIR, MODEL_BEST
from train_model import loader, model

def predict():
    if not MODEL_BEST.exists():
        print(f"未找到模型文件: {MODEL_BEST}")
        print("请先运行 train_model.py 完成训练")
        sys.exit(1)

    val_date_cat = MANAGE_DATA_DIR / "val" / "cat"
    val_date_dog = MANAGE_DATA_DIR / "val" / "dog"
    input_val = [val_date_cat, val_date_dog]
    datas = loader(input_val, is_train=False)

    net = model()

    cuda_use = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_use else "cpu")

    op = torch.load(MODEL_BEST, map_location=device)
    net.load_state_dict(op["model"])

    net.to(device)
    net.eval()

    val_loader = DataLoader(datas, shuffle=False, batch_size=32)

    corrent = 0.0
    total = 0.0
    with torch.no_grad():
        for epoch in val_loader:
            input = epoch[0].to(device)
            label = epoch[1].to(device)
            logitcal = net(input)
            prob = torch.sigmoid(logitcal)
            prob = (prob > 0.5).long()
            corrent += (prob == label).sum().item()
            total += label.size(0)

    print(f"验证结果acc:{corrent / total:.4f}")

if __name__ == "__main__":
    predict()