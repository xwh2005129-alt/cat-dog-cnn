import os

from PIL import Image
from torchvision import transforms

from paths import KAGGLE_DIR, MANAGE_DATA_DIR

cat = KAGGLE_DIR / "cat"
dog = KAGGLE_DIR / "dog"
test_dog = KAGGLE_DIR / "test" / "dog"
test_cat = KAGGLE_DIR / "test" / "cat"
val_dog = KAGGLE_DIR / "val" / "dog"
val_cat = KAGGLE_DIR / "val" / "cat"

new_cat = MANAGE_DATA_DIR / "cat"
new_dog = MANAGE_DATA_DIR / "dog"
new_cat_test = MANAGE_DATA_DIR / "test" / "cat"
new_cat_val = MANAGE_DATA_DIR / "val" / "cat"
new_dog_test = MANAGE_DATA_DIR / "test" / "dog"
new_dog_val = MANAGE_DATA_DIR / "val" / "dog"

os.makedirs(MANAGE_DATA_DIR, exist_ok=True)
os.makedirs(new_cat, exist_ok=True)
os.makedirs(new_dog, exist_ok=True)
os.makedirs(new_cat_test, exist_ok=True)
os.makedirs(new_cat_val, exist_ok=True)
os.makedirs(new_dog_test, exist_ok=True)
os.makedirs(new_dog_val, exist_ok=True)

resize = transforms.Resize([224, 224])

for src_dir, dst_dir in [
    (cat, new_cat),
    (dog, new_dog),
    (test_cat, new_cat_test),
    (test_dog, new_dog_test),
    (val_cat, new_cat_val),
    (val_dog, new_dog_val),
]:
    for f in os.listdir(src_dir):
        dst = dst_dir / f
        data = Image.open(src_dir / f)
        data = resize(data)
        data.save(dst)
