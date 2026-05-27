import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import os

print("Starting predict test with custom model...")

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

try:
    print("Loading model...")
    model = SimpleFlowerNet(num_classes=5)
    model.load_state_dict(torch.load("./models/best_model.pth", map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    data_dir = "./data/train"
    correct = 0
    total = 0
    
    print("\nTesting all flower categories:")
    print("-" * 60)
    
    for class_name in class_names:
        class_dir = os.path.join(data_dir, class_name)
        if os.path.exists(class_dir):
            images = [f for f in os.listdir(class_dir) if f.endswith(".jpg")]
            print(f"\n{class_name}: {len(images)} images")
            
            for img_file in images:
                img_path = os.path.join(class_dir, img_file)
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(img_tensor)
                    _, preds = torch.max(outputs, 1)
                    prob = torch.nn.functional.softmax(outputs, dim=1)[0]

                result = class_names[preds[0]]
                confidence = prob[preds[0]].item()
                
                is_correct = result == class_name
                total += 1
                if is_correct:
                    correct += 1
                
                status = "✓" if is_correct else "✗"
                print(f"  {status} {img_file}: {result} ({confidence:.2f})")
    
    accuracy = correct / total if total > 0 else 0
    print(f"\n{'-' * 60}")
    print(f"Total accuracy: {correct}/{total} ({accuracy:.2%})")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
