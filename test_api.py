import requests
import os

# 测试预测API
url = "http://127.0.0.1:5000/predict"
test_image_path = "./data/train/sunflower/1.jpg"

if os.path.exists(test_image_path):
    with open(test_image_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(url, files=files)
        print("状态码:", response.status_code)
        print("响应内容:", response.json())
else:
    print(f"文件不存在: {test_image_path}")