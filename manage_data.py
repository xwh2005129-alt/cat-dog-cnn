import os
import random
import shutil

from paths import KAGGLE_DIR

path = KAGGLE_DIR / "train"
cat = KAGGLE_DIR / "cat"
dog = KAGGLE_DIR / "dog"
val_cat = KAGGLE_DIR / "val" / "cat"
val_dog = KAGGLE_DIR / "val" / "dog"
test_cat = KAGGLE_DIR / "test" / "cat"
test_dog = KAGGLE_DIR / "test" / "dog"

if not path.exists():
    raise FileNotFoundError(f"未找到训练数据目录: {path}")

fils = os.listdir(path)

os.makedirs(cat, exist_ok=True)
os.makedirs(dog, exist_ok=True)
os.makedirs(val_cat, exist_ok=True)
os.makedirs(val_dog, exist_ok=True)
os.makedirs(test_cat, exist_ok=True)
os.makedirs(test_dog, exist_ok=True)

cat_fils = []
dog_fils = []

for fil in fils:
    if fil[:3] == "cat":
        cat_fils.append(fil)
    else:
        dog_fils.append(fil)

random.shuffle(cat_fils)
random.shuffle(dog_fils)

cattrain = cat_fils[:10000]
cat_val = cat_fils[10000:11250]
cat_test = cat_fils[11250:]

dogtrain = dog_fils[:10000]
dog_val = dog_fils[10000:11250]
dog_test = dog_fils[11250:]

for fil_cat_train in cattrain:
    csrc = path / fil_cat_train
    cdst = cat / fil_cat_train
    shutil.move(str(csrc), str(cdst))

for fil_dog_train in dogtrain:
    dsrc = path / fil_dog_train
    ddst = dog / fil_dog_train
    shutil.move(str(dsrc), str(ddst))

for fil_cat_val in cat_val:
    csrc = path / fil_cat_val
    cdst = val_cat / fil_cat_val
    shutil.move(str(csrc), str(cdst))

for fil_dog_val in dog_val:
    dsrc = path / fil_dog_val
    ddst = val_dog / fil_dog_val
    shutil.move(str(dsrc), str(ddst))

for fil_cat_test in cat_test:
    csrc = path / fil_cat_test
    cdst = test_cat / fil_cat_test
    shutil.move(str(csrc), str(cdst))

for fil_dog_test in dog_test:
    dsrc = path / fil_dog_test
    ddst = test_dog / fil_dog_test
    shutil.move(str(dsrc), str(ddst))
