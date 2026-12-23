@echo off
rem Performance test, about 8 minutes. Plug in the charger and do not touch the mouse or keyboard.
rem Results are added to ZSGame_perf.txt next to this file. Press Esc in the game to stop one run.
cd /d "%~dp0"
echo [1/4] Full test (about 5 minutes)
start "" /wait "ZSGame.exe" -- --perf=full --perf-tag=vulkan
echo [2/4] Direct3D 12
start "" /wait "ZSGame.exe" --rendering-driver d3d12 -- --perf=quick --perf-tag=d3d12
echo [3/4] Separate render thread
start "" /wait "ZSGame.exe" --render-thread separate -- --perf=quick --perf-tag=render-thread
echo [4/4] Mobile renderer
start "" /wait "ZSGame.exe" --rendering-method mobile -- --perf=quick --perf-tag=mobile
echo Done. Please send back this file: %~dp0ZSGame_perf.txt
if exist "ZSGame_perf.txt" start "" notepad "ZSGame_perf.txt"
pause
