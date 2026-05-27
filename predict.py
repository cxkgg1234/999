import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
#cxk11111

print("Starting batch prediction...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]

# 自定义模型结构
class SimpleFlowerNet(nn.Module):
    def __init__(self, num_classes=5):
        super(SimpleFlowerNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 加载模型
print("Loading model...")
model = SimpleFlowerNet(num_classes=5)
model.load_state_dict(torch.load("./models/best_model.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded successfully!")

# 预处理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 收集所有图片
data_dir = "./data/train"
all_images = []
all_labels = []

for class_name in class_names:
    class_dir = os.path.join(data_dir, class_name)
    if os.path.exists(class_dir):
        images = [f for f in os.listdir(class_dir) if f.endswith(".jpg")]
        for img_file in images:
            img_path = os.path.join(class_dir, img_file)
            all_images.append(img_path)
            all_labels.append(class_name)

print(f"\nFound {len(all_images)} images to predict")

# 对所有图片进行推理
results = []
for img_path in all_images:
    img = Image.open(img_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, preds = torch.max(outputs, 1)
        prob = torch.nn.functional.softmax(outputs, dim=1)[0]

    result = class_names[preds[0]]
    confidence = prob[preds[0]].item()
    results.append({
        'image': img,
        'true_label': os.path.basename(os.path.dirname(img_path)),
        'predicted': result,
        'confidence': confidence
    })

# 创建大图显示所有结果
rows = 5
cols = 5
fig, axes = plt.subplots(rows, cols, figsize=(20, 20))
fig.suptitle('花朵识别结果', fontsize=16, fontproperties='SimHei')

for idx, result in enumerate(results):
    row = idx // cols
    col = idx % cols
    ax = axes[row, col]
    
    ax.imshow(result['image'])
    
    true_label = result['true_label']
    predicted = result['predicted']
    confidence = result['confidence']
    is_correct = true_label == predicted
    
    title_color = 'green' if is_correct else 'red'
    title_text = f"真实: {true_label}\n预测: {predicted}\n置信度: {confidence:.2f}"
    
    ax.set_title(title_text, fontsize=10, color=title_color, fontproperties='SimHei')
    ax.axis('off')

plt.tight_layout()
plt.savefig("./all_predictions.png", dpi=150, bbox_inches='tight')
print("\n结果已保存到 all_predictions.png")

# 统计准确率
correct = sum(1 for r in results if r['true_label'] == r['predicted'])
total = len(results)
accuracy = correct / total * 100

print(f"\n预测统计:")
print(f"总图片数: {total}")
print(f"正确识别: {correct}")
print(f"错误识别: {total - correct}")
print(f"准确率: {accuracy:.2f}%")

# 按类别统计
print(f"\n按类别统计:")
for class_name in class_names:
    class_results = [r for r in results if r['true_label'] == class_name]
    class_correct = sum(1 for r in class_results if r['true_label'] == r['predicted'])
    class_total = len(class_results)
    class_acc = class_correct / class_total * 100 if class_total > 0 else 0
    print(f"{class_name}: {class_correct}/{class_total} ({class_acc:.2f}%)")

plt.show()