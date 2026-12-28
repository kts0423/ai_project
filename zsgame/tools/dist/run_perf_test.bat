@echo off
rem Performance test, about 7 minutes. Plug in the charger and do not touch the mouse or keyboard.
rem Results are added to ZSGame_perf.txt next to this file. Press Esc in the game to stop.
cd /d "%~dp0"
echo Performance test (about 7 minutes)
start "" /wait "ZSGame.exe" -- --perf=full --perf-tag=v0.108.0
echo Done. Please send back this file: %~dp0ZSGame_perf.txt
if exist "ZSGame_perf.txt" start "" notepad "ZSGame_perf.txt"
pause
