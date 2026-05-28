import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import os
import copy
from PIL import Image
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = 5
batch_size = 8
epochs = 200
lr = 0.0005
data_dir = "./data"

print(f"Using device: {device}")

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(45),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.15),
    transforms.RandomAffine(degrees=30, translate=(0.2, 0.2), scale=(0.7, 1.3), shear=15),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

tta_transforms = [
    val_transform,
    transforms.Compose([transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)), transforms.RandomHorizontalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)), transforms.RandomVerticalFlip(p=1.0), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)), transforms.RandomRotation(15), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
    transforms.Compose([transforms.Resize((256, 256)), transforms.RandomCrop((224, 224)), transforms.ColorJitter(brightness=0.2, contrast=0.2), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
]

full_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"))
val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"))
combined_dataset = ConcatDataset([full_dataset, val_dataset])

train_size = int(0.85 * len(combined_dataset))
val_size = len(combined_dataset) - train_size
train_indices, val_indices = torch.utils.data.random_split(range(len(combined_dataset)), [train_size, val_size])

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

    def get_original_image(self, idx):
        original_idx = self.indices[idx]
        img, label = self.dataset[original_idx]
        return img, label

train_dataset = TransformedDataset(combined_dataset, train_indices, train_transform)
val_dataset_tta = TransformedDataset(combined_dataset, val_indices, val_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset_tta, batch_size=batch_size, shuffle=False, num_workers=0)

class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
class_names_cn = ["雏菊", "蒲公英", "玫瑰", "向日葵", "郁金香"]
print(f"训练集数量：{len(train_dataset)}")
print(f"验证集数量：{len(val_dataset_tta)}")

def mixup_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

for param in model.layer1.parameters():
    param.requires_grad = True
for param in model.layer2.parameters():
    param.requires_grad = True
for param in model.layer3.parameters():
    param.requires_grad = True
for param in model.layer4.parameters():
    param.requires_grad = True

num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 2048),
    nn.BatchNorm1d(2048),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(2048, 1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(512, num_classes)
)
model = model.to(device)

class_counts = [100, 100, 100, 100, 100]
class_weights = torch.tensor([max(class_counts)/c for c in class_counts], dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

optimizer = optim.AdamW([
    {'params': model.layer1.parameters(), 'lr': lr * 0.01},
    {'params': model.layer2.parameters(), 'lr': lr * 0.02},
    {'params': model.layer3.parameters(), 'lr': lr * 0.05},
    {'params': model.layer4.parameters(), 'lr': lr * 0.1},
    {'params': model.fc.parameters(), 'lr': lr}
], weight_decay=0.0005)

scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

def predict_with_tta(model, img_pil, device):
    model.eval()
    probs_list = []
    with torch.no_grad():
        for tta_transform in tta_transforms:
            img_tensor = tta_transform(img_pil).unsqueeze(0).to(device)
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]
            probs_list.append(probs)
    avg_probs = torch.stack(probs_list).mean(dim=0)
    _, preds = torch.max(avg_probs, 0)
    return preds.item(), avg_probs

train_loss_list = []
val_acc_list = []
best_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())
patience = 40
patience_counter = 0
use_mixup = True

for epoch in range(epochs):
    print(f"Epoch {epoch+1}/{epochs}")
    print("-" * 10)

    model.train()
    running_train_loss = 0.0
    running_train_correct = 0.0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        if use_mixup and np.random.rand() < 0.4:
            inputs, labels_a, labels_b, lam = mixup_data(inputs, labels, alpha=0.6)
            outputs = model(inputs)
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            _, preds = torch.max(outputs, 1)
            running_train_correct += (lam * preds.eq(labels_a.data).cpu().sum().float() + 
                                     (1 - lam) * preds.eq(labels_b.data).cpu().sum().float())
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            running_train_correct += torch.sum(preds == labels.data).float()

        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * inputs.size(0)

    train_loss = running_train_loss / len(train_dataset)
    train_acc = running_train_correct.double() / len(train_dataset)
    train_loss_list.append(train_loss)

    model.eval()
    running_val_correct = 0
    for idx in range(len(val_dataset_tta)):
        img_pil, label = val_dataset_tta.get_original_image(idx)
        pred, probs = predict_with_tta(model, img_pil, device)
        if pred == label:
            running_val_correct += 1

    val_acc = running_val_correct / len(val_dataset_tta)
    val_acc_list.append(val_acc)

    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Acc (TTA): {val_acc:.4f}")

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

model.load_state_dict(best_model_wts)

print("\n" + "="*50)
print("最终模型评估（使用TTA）:")
print("="*50)

model.eval()
results_by_class = {c: [] for c in class_names}

for idx in range(len(val_dataset_tta)):
    img_pil, label = val_dataset_tta.get_original_image(idx)
    pred, probs = predict_with_tta(model, img_pil, device)
    confidence = probs[pred].item()
    is_correct = pred == label
    results_by_class[class_names[label]].append({
        'image': img_pil,
        'true_label': class_names[label],
        'predicted': class_names[pred],
        'confidence': confidence,
        'correct': is_correct
    })

total_correct = 0
total_count = 0
for i, class_name in enumerate(class_names):
    class_results = results_by_class[class_name]
    class_correct = sum(1 for r in class_results if r['correct'])
    class_total = len(class_results)
    class_acc = class_correct / class_total * 100 if class_total > 0 else 0
    print(f"{class_names_cn[i]} ({class_name}): {class_correct}/{class_total} ({class_acc:.1f}%)")
    total_correct += class_correct
    total_count += class_total

overall_acc = total_correct / total_count * 100
print(f"\n总体准确率: {overall_acc:.1f}%")

print("\n每个类别最佳2张预测结果:")
for i, class_name in enumerate(class_names):
    class_results = results_by_class[class_name]
    sorted_results = sorted(class_results, key=lambda x: (x['correct'], x['confidence']), reverse=True)
    best_2 = sorted_results[:2]
    print(f"\n{class_names_cn[i]}:")
    for r in best_2:
        status = "✓" if r['correct'] else "✗"
        print(f"  {status} 预测: {class_names_cn[class_names.index(r['predicted'])]} ({r['confidence']:.2f})")

fig, axes = plt.subplots(5, 2, figsize=(10, 25))
fig.suptitle(f'Flower Classification - Best Predictions (Accuracy: {overall_acc:.1f}%)', fontsize=16, fontweight='bold')

for row, class_name in enumerate(class_names):
    class_results = results_by_class[class_name]
    sorted_results = sorted(class_results, key=lambda x: (x['correct'], x['confidence']), reverse=True)
    best_2 = sorted_results[:2]

    for col, result in enumerate(best_2):
        ax = axes[row, col]
        ax.imshow(result['image'])
        color = 'green' if result['correct'] else 'red'
        title = f"{class_names_cn[class_names.index(result['predicted'])]}"
        if not result['correct']:
            title += f"\n(True:{class_names_cn[class_names.index(result['true_label'])]})"
        ax.set_title(title, fontsize=12, color=color)
        ax.axis('off')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("./best_predictions.png", dpi=150, bbox_inches='tight', facecolor='white')
print("\n最佳预测结果已保存到 best_predictions.png")
plt.show()

print(f"\n训练完成！最佳验证准确率：{best_acc:.4f}")
