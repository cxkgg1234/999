import torch
from torchvision import models
import torch.nn as nn

device = torch.device("cpu")
num_classes = 5

# 加载模型（与train.py一致的ResNet34）
model = models.resnet34()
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
model.load_state_dict(torch.load("./models/best_model.pth", map_location=device))
model = model.to(device)
model.eval()

# 导出为ONNX（使用更高版本的opset）
dummy_input = torch.randn(1, 3, 224, 224, device=device)
torch.onnx.export(
    model,
    dummy_input,
    "./models/flower_model.onnx",
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)
print("ONNX模型导出完成！")
print("模型路径: ./models/flower_model.onnx")
print("输入格式: [batch_size, 3, 224, 224]")
print("输出格式: [batch_size, 5] - 对应5个花卉类别")