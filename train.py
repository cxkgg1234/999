import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import os
import copy

# -------------------------- 配置参数 --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 5  # 玫瑰、郁金香、雏菊、蒲公英、向日葵
batch_size = 4
epochs = 80
lr = 0.0005
data_dir = "./data"

# -------------------------- 数据预处理 --------------------------
# 更强的数据增强
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.2),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载原始数据集（不应用变换）
full_train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"))
full_val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"))

# 合并数据集
combined_dataset = torch.utils.data.ConcatDataset([full_train_dataset, full_val_dataset])

# 重新划分为训练集和验证集 (80%训练，20%验证)
train_size = int(0.8 * len(combined_dataset))
val_size = len(combined_dataset) - train_size
train_indices, val_indices = random_split(range(len(combined_dataset)), [train_size, val_size])

# 创建带变换的数据集
class TransformedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        img, label = self.dataset[original_idx]
        if self.transform:
            img = self.transform(img)
        return img, label

train_dataset = TransformedDataset(combined_dataset, train_indices, train_transform)
val_dataset = TransformedDataset(combined_dataset, val_indices, val_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# 类别映射
class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
print(f"训练集数量：{len(train_dataset)}")
print(f"验证集数量：{len(val_dataset)}")

# -------------------------- 加载模型（迁移学习） --------------------------
model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)

# 冻结大部分层，只解冻最后几层
for param in model.parameters():
    param.requires_grad = False

# 解冻layer3和layer4进行微调
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

# 替换全连接层
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 128),
    nn.BatchNorm1d(128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, num_classes)
)
model = model.to(device)

# 损失函数与优化器（带权重）
class_counts = [10, 10, 10, 10, 10]
class_weights = torch.tensor([len(train_dataset)/(num_classes*c) for c in class_counts]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

# 分层学习率
optimizer = optim.AdamW([
    {'params': model.layer3.parameters(), 'lr': lr * 0.05},
    {'params': model.layer4.parameters(), 'lr': lr * 0.1},
    {'params': model.fc.parameters(), 'lr': lr}
], weight_decay=0.01)

scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

# -------------------------- 训练与验证 --------------------------
train_loss_list = []
val_loss_list = []
train_acc_list = []
val_acc_list = []

best_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())
patience = 20
patience_counter = 0

for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    print("-" * 10)

    # 训练阶段
    model.train()
    running_train_loss = 0.0
    running_train_correct = 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        _, preds = torch.max(outputs, 1)

        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * inputs.size(0)
        running_train_correct += torch.sum(preds == labels.data)

    train_loss = running_train_loss / len(train_dataset)
    train_acc = running_train_correct.double() / len(train_dataset)
    train_loss_list.append(train_loss)
    train_acc_list.append(train_acc)

    # 验证阶段
    model.eval()
    running_val_loss = 0.0
    running_val_correct = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)

            running_val_loss += loss.item() * inputs.size(0)
            running_val_correct += torch.sum(preds == labels.data)

    val_loss = running_val_loss / len(val_dataset)
    val_acc = running_val_correct.double() / len(val_dataset)
    val_loss_list.append(val_loss)
    val_acc_list.append(val_acc)

    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), "./models/best_model.pth")
        print(f"保存最佳模型，准确率：{best_acc:.4f}")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"早停触发，训练结束")
            break

    scheduler.step()

# 加载最佳模型
model.load_state_dict(best_model_wts)

# -------------------------- 训练过程可视化 --------------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_loss_list, label="Train Loss")
plt.plot(val_loss_list, label="Val Loss")
plt.title("Loss Curve")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_acc_list, label="Train Acc")
plt.plot(val_acc_list, label="Val Acc")
plt.title("Accuracy Curve")
plt.legend()
plt.savefig("./train_process.png")
plt.show()

print(f"\n训练完成！最佳验证准确率：{best_acc:.4f}")