@echo off
chcp 65001 >nul 2>&1
echo ==============================================!
echo  启动 Neo4j + 3个Python服务 (py310环境)!
echo ==============================================!
echo.

:: 获取脚本所在目录（自动定位到D:\pythoncode\知识图谱）!
set "ROOT_DIR=%~dp0"

:: 1. 启动 Neo4j (控制台模式)!
echo [1/4] 启动 Neo4j 服务 (console模式)...!
start powershell -Command "neo4j.bat console; pause"
timeout /t 3 /nobreak >nul

:: 2. 启动 Medical_Intention app.py（相对路径）!
echo [2/4] 启动 Medical_Intention app.py...!
start powershell -Command "conda activate py310; Set-Location '%ROOT_DIR%'; python '.\NLU\Medical_Intention\app.py'; pause"
timeout /t 2 /nobreak >nul

:: 3. 启动 Slot_filling solt_app.py（相对路径）!
echo [3/4] 启动 Slot_filling solt_app.py...!
start powershell -Command "conda activate py310; Set-Location '%ROOT_DIR%'; python '.\NLU\Slot_filling\solt_app.py'; pause"
timeout /t 2 /nobreak >nul

:: 4. 启动 streamlit main.py（相对路径）!
echo [4/4] 启动 streamlit main.py...!
start powershell -Command "conda activate py310; Set-Location '%ROOT_DIR%'; streamlit run '.\main.py'; pause"

echo.
echo ==============================================!
echo  所有服务已启动完成！!
echo ==============================================!
pause