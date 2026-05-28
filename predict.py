import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image, ImageDraw, ImageFont
import os

print("Starting prediction with ResNet152 + TTA...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

class_names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
class_names_cn = ["雏菊", "蒲公英", "玫瑰", "向日葵", "郁金香"]

tta_transforms = [
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
    transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop((224, 224)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
]

print("Loading model...")
model = models.resnet152()
num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 2048),
    nn.BatchNorm1d(2048),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(2048, 1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(256, 5)
)
model.load_state_dict(torch.load("./models/best_model.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded successfully!")

def predict_with_tta(img_pil):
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

data_dir = "./data/val"
results_by_class = {c: [] for c in class_names}

for class_name in class_names:
    class_dir = os.path.join(data_dir, class_name)
    if os.path.exists(class_dir):
        images = [f for f in os.listdir(class_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        for img_file in images:
            img_path = os.path.join(class_dir, img_file)
            img = Image.open(img_path).convert("RGB")
            pred, probs = predict_with_tta(img)
            confidence = probs[pred].item()
            is_correct = pred == class_names.index(class_name)
            results_by_class[class_name].append({
                'image': img,
                'true_label': class_name,
                'true_label_cn': class_names_cn[class_names.index(class_name)],
                'predicted': class_names[pred],
                'predicted_cn': class_names_cn[pred],
                'confidence': confidence,
                'correct': is_correct
            })

print("\n" + "="*50)
print("验证集预测结果:")
print("="*50)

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

all_best_results = []
for class_name in class_names:
    class_results = results_by_class[class_name]
    sorted_results = sorted(class_results, key=lambda x: (x['correct'], x['confidence']), reverse=True)
    best_2 = sorted_results[:2]
    all_best_results.extend(best_2)

img_width = 320
img_height = 320
label_height = 50
gap = 30
cols = 2
rows = (len(all_best_results) + cols - 1) // cols

canvas_width = cols * img_width + (cols + 1) * gap
canvas_height = rows * (img_height + label_height) + (rows + 1) * gap + 60

canvas = Image.new('RGB', (canvas_width, canvas_height), '#f5f5f5')
draw = ImageDraw.Draw(canvas)

try:
    font_title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    font_label = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
except:
    font_title = ImageFont.load_default()
    font_label = ImageFont.load_default()

title = f"Flower Classification Results (Accuracy: {overall_acc:.1f}%)"
title_bbox = draw.textbbox((0, 0), title, font=font_title)
title_width = title_bbox[2] - title_bbox[0]
draw.text(((canvas_width - title_width) // 2, 15), title, fill='#2c3e50', font=font_title)

for idx, result in enumerate(all_best_results):
    row = idx // cols
    col = idx % cols
    
    x = gap + col * (img_width + gap)
    y = 60 + gap + row * (img_height + label_height + gap)
    
    img = result['image'].resize((img_width, img_height), Image.Resampling.LANCZOS)
    
    border_color = '#27ae60' if result['correct'] else '#e74c3c'
    border_width = 4
    
    bordered_img = Image.new('RGB', (img_width + border_width * 2, img_height + border_width * 2), border_color)
    bordered_img.paste(img, (border_width, border_width))
    
    canvas.paste(bordered_img, (x - border_width, y - border_width))
    
    label_y = y + img_height
    label_bg_height = label_height + border_width
    draw.rectangle([x - border_width, label_y, x + img_width + border_width, label_y + label_bg_height], fill=border_color)
    
    text = f"{result['predicted_cn']}"
    text_bbox = draw.textbbox((0, 0), text, font=font_label)
    text_width = text_bbox[2] - text_bbox[0]
    text_x = x + (img_width - text_width) // 2
    draw.text((text_x, label_y + 12), text, fill='white', font=font_label)

canvas.save("./best_predictions.png")
print("\n最佳预测结果已保存到 best_predictions.png")

print("\n每个类别最佳2张预测结果:")
for i, class_name in enumerate(class_names):
    class_results = results_by_class[class_name]
    sorted_results = sorted(class_results, key=lambda x: (x['correct'], x['confidence']), reverse=True)
    best_2 = sorted_results[:2]
    print(f"\n{class_names_cn[i]}:")
    for r in best_2:
        status = "PASS" if r['correct'] else "FAIL"
        print(f"  [{status}] {r['predicted_cn']}")
