@echo off
echo ========================================
echo 医疗知识图谱问答系统 - 启动脚本
echo ========================================
echo.

echo [步骤 1/3] 检查 Python 环境...
python --version
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

echo.
echo [步骤 2/3] 激活虚拟环境并安装依赖...
cd /d "%~dp0backend"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

pip install -r requirements.txt -q
if errorlevel 1 (
    echo [警告] 依赖安装可能存在问题
)

echo.
echo [步骤 3/3] 启动 FastAPI 服务器...
echo.
echo ========================================
echo 后端服务器启动中...
echo ========================================
echo API 地址: http://localhost:8000
echo 文档地址: http://localhost:8000/docs
echo 按 Ctrl+C 停止
echo ========================================
echo.

python main.py

pause
