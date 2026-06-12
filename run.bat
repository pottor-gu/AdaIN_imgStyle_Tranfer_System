@echo off

REM 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 未找到Python，请先安装Python 3.8+
    echo 您可以从 https://www.python.org/downloads/ 下载并安装Python
    pause
    exit /b 1
)

REM 检查依赖包
python -c "import torch, torchvision, PIL, PyQt5" >nul 2>&1
if %errorlevel% neq 0 (
    echo 缺少依赖包，正在安装...
    pip install torch torchvision Pillow PyQt5 -i https://pypi.tuna.tsinghua.edu.cn/simple
    if %errorlevel% neq 0 (
        echo 依赖包安装失败
        pause
        exit /b 1
    )
)

REM 运行应用
echo 启动风格迁移系统...
python main.py

pause
