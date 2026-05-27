import torch
from torchvision import models
import torch.nn as nn

device = torch.device("cpu")
num_classes = 5

# 加载模型
model = models.resnet18()
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, num_classes)
model.load_state_dict(torch.load("./models/best_model.pth", map_location=device))
model = model.to(device)
model.eval()

# 导出为ONNX
dummy_input = torch.randn(1, 3, 224, 224, device=device)
torch.onnx.export(
    model,
    dummy_input,
    "./models/flower_model.onnx",
    opset_version=11,
    input_names=["input"],
    output_names=["output"]
)
print("ONNX模型导出完成")