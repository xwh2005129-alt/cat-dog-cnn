import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from paths import MANAGE_DATA_DIR, MODEL_BEST, MODEL_DIR

x_cat = MANAGE_DATA_DIR / "cat"
x_dog = MANAGE_DATA_DIR / "dog"
test_dog = MANAGE_DATA_DIR / "test" / "dog"
test_cat = MANAGE_DATA_DIR / "test" / "cat"

class MyDataset():
    def __init__(self):
        self.x_test=[test_cat,test_dog]
        self.x_train=[x_cat,x_dog]
dataset=MyDataset()
        
#----------------------------数据加载器----------------------------#
_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def _list_images(folder):
    return [
        str(folder / f)
        for f in os.listdir(folder)
        if f.lower().endswith(_IMAGE_EXT)
    ]

class loader(Dataset):
    def __init__(self, x,is_train=True):
        self.cat = _list_images(x[0])
        self.dog = _list_images(x[1])
        if is_train:
            self.transform=transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ToTensor()
            ])
        else:
            self.transform=transforms.Compose([
                transforms.Resize((224,224)),
                transforms.ToTensor()
            ])

    def __getitem__(self, key):
        if key < len(self.cat):
            path = self.cat[key]
            label = 0
        else:
            path = self.dog[key - len(self.cat)]
            label = 1
        with Image.open(path) as img:
            data = img.convert("RGB")
        data = self.transform(data)
        return data, label
    
    def __len__(self):
        return len(self.cat)+len(self.dog)





#------------------------------模型------------------------------#

class model(nn.Module):
    def __init__(self,kernel_size=3,stride=1,padding=0):
        super().__init__()

        self.Conv1=nn.Conv2d(3,16,kernel_size,padding=1)                      #Conv2d自带权重和偏置
        self.Conv2=nn.Conv2d(16,64,kernel_size,padding=1)
        self.Conv3=nn.Conv2d(64,128,kernel_size,padding=1)

        self.Pool1=nn.MaxPool2d(2,stride*2,padding)
        self.Pool2=nn.MaxPool2d(2,stride*2,padding)
        self.Pool3=nn.MaxPool2d(2,stride*2,padding)

        self.RU1=nn.ReLU()
        self.RU2=nn.ReLU()
        self.RU3=nn.ReLU()
        
        self.Linear = nn.Linear(128 * 28 * 28, 1)
        
    def forward(self,x):
        x=self.Pool1(self.RU1(self.Conv1(x)))
        x=self.Pool2(self.RU2(self.Conv2(x)))
        x=self.Pool3(self.RU3(self.Conv3(x)))

        x=x.view(x.size(0),-1)
        logits=self.Linear(x)
        return logits.squeeze(-1)
    
net = model()
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(net.parameters(), lr=9e-6, betas=(0.9, 0.999))


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)

    best_model = str(MODEL_BEST)

    print("准备数据集")
    train_dataset = loader(dataset.x_train)
    print(f"训练集实际大小: {len(train_dataset)}")
    test_dataset = loader(dataset.x_test,is_train=False)
    print(f"测试集实际大小: {len(test_dataset)}")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    loader_kwargs = {
        "batch_size": 32,
        "num_workers": 2 if use_cuda else 0,
        "pin_memory": use_cuda,
    }

    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=True, **loader_kwargs
    )
    test_loader = DataLoader(
        test_dataset, shuffle=False, **loader_kwargs,
    )
    print(f"每个 epoch 约 {len(train_loader)} 个 batch")

    epochs = 13
    best_acc=0.0

    if os.path.exists(best_model):
        op=torch.load(best_model,map_location=device)
        net.load_state_dict(op["model"])
        best_acc=op["best_acc"]
        print("已从best加载权重")

    

    net.to(device)
    if use_cuda:
        print(f"使用设备: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"使用设备: {device}")
    
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(train_loader):
            inputs = batch[0].to(device, non_blocking=use_cuda)
            labels = batch[1].float().to(device, non_blocking=use_cuda)

            logits = net(inputs)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_count += 1

        if batch_count == 0:
            print("没有训练 batch，请检查 data/manage_data 路径和图片数量")
            return

        avg_loss = running_loss / batch_count
        print(f"epoch {epoch + 1} 平均 loss: {avg_loss:.4f}")


        net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch[0].to(device, non_blocking=use_cuda)
                labels = batch[1].to(device, non_blocking=use_cuda)
                logits = net(inputs)
                prob = torch.sigmoid(logits)
                pred = (prob > 0.5).long()
                correct += (pred == labels).sum().item()      
                total += labels.size(0)

        acc=correct/total
        if acc > best_acc:
            best_acc=acc            
            torch.save({"model":net.state_dict(),"best_acc":best_acc},best_model)
            print(f"模型已保存到 {MODEL_BEST}")
                    
        print(f"acc: {correct / total:.4f}")



if __name__ == "__main__":
    print("程序开始")
    train()

     
    
