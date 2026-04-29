@echo off
echo ========================================
echo 医疗知识图谱问答系统 - 前端启动脚本
echo ========================================
echo.

echo [步骤 1/3] 检查 Node.js 环境...
node --version
if errorlevel 1 (
    echo [错误] 未找到 Node.js，请先安装 Node.js 16+
    echo 下载地址: https://nodejs.org/
    pause
    exit /b 1
)

echo.
echo [步骤 2/3] 安装依赖...
cd /d "%~dp0frontend"

if not exist "node_modules" (
    echo 正在安装依赖，这可能需要几分钟...
    npm install
    if errorlevel 1 (
        echo [错误] 依赖安装失败
        pause
        exit /b 1
    )
)

echo.
echo [步骤 3/3] 启动开发服务器...
echo.
echo ========================================
echo 前端开发服务器启动中...
echo ========================================
echo 访问地址: http://localhost:3000
echo API 代理: http://localhost:8000
echo 按 Ctrl+C 停止
echo ========================================
echo.

npm run dev

pause
