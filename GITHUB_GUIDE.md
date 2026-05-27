# GitHub 连接指南

## 一、基础配置

### 1. 安装 Git
下载并安装 Git: https://git-scm.com/download/win

### 2. 配置用户信息
```bash
git config --global user.name "你的GitHub用户名"
git config --global user.email "你的GitHub邮箱"
```

### 3. 生成 SSH 密钥（推荐）
```bash
ssh-keygen -t rsa -C "你的GitHub邮箱"
```
- 密钥默认保存在 `C:\Users\你的用户名\.ssh\`
- 将 `id_rsa.pub` 的内容添加到 GitHub → Settings → SSH Keys

## 二、项目初始化与关联

### 1. 在 GitHub 创建新仓库
- 登录 GitHub → 点击右上角 "+" → New repository
- 填写仓库名称（如 `flower-classification`）
- 选择 Public/Private
- **不要**勾选 "Initialize this repository with a README"
- 点击 Create repository

### 2. 本地项目初始化
```bash
# 进入项目目录
cd c:\Users\37888\Desktop\新建文件夹

# 初始化 Git 仓库
git init

# 添加所有文件到暂存区
git add .

# 提交到本地仓库
git commit -m "Initial commit: 花朵分类识别系统"
```

### 3. 关联远程仓库
```bash
# 添加远程仓库（SSH方式）
git remote add origin git@github.com:你的用户名/仓库名.git

# 验证远程仓库
git remote -v
```

### 4. 推送到 GitHub
```bash
# 首次推送并设置上游分支
git push -u origin master

# 之后推送只需
git push
```

## 三、常用 Git 命令

| 命令 | 说明 |
|------|------|
| `git status` | 查看文件状态 |
| `git add 文件名` | 添加文件到暂存区 |
| `git commit -m "信息"` | 提交到本地仓库 |
| `git push` | 推送到远程仓库 |
| `git pull` | 从远程仓库拉取 |
| `git log` | 查看提交历史 |
| `git branch` | 查看分支 |
| `git checkout -b 分支名` | 创建并切换分支 |

## 四、注意事项

### .gitignore 文件
建议在项目根目录创建 `.gitignore` 文件，排除不需要提交的文件：
```
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
*.so
*.egg
*.egg-info/
dist/
build/
models/*.pth
train_process.png
.pytest_cache/
.env
.venv/
```

### 常见问题

**Q: 推送时被拒绝？**
```
! [rejected] master -> master (fetch first)
```
解决：`git pull origin master --rebase` 然后再推送

**Q: SSH 连接失败？**
- 检查 SSH 密钥是否正确添加到 GitHub
- 验证连接：`ssh -T git@github.com`

**Q: 如何更新代码？**
```bash
git add .
git commit -m "更新说明"
git push
```

## 五、项目结构建议

```
flower-classification/
├── README.md          # 项目说明
├── .gitignore         # Git忽略文件
├── requirements.txt   # Python依赖
├── app.py             # Flask Web应用
├── train.py           # 模型训练脚本
├── predict.py         # 预测脚本
├── export_onnx.py     # ONNX导出脚本
├── data/              # 数据集
│   ├── train/
│   └── val/
├── models/            # 模型文件
│   └── best_model.pth
└── templates/          # Flask模板
    └── index.html
```

## 六、快速开始

```bash
# 克隆仓库
git clone git@github.com:你的用户名/仓库名.git

# 安装依赖
pip install -r requirements.txt

# 运行应用
python app.py

# 训练模型
python train.py
```