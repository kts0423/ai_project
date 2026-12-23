@echo off
rem Performance test, about 8 minutes. Plug in the charger and do not touch the mouse or keyboard.
rem Results are added to ZSGame_perf.txt next to this file. Press Esc in the game to stop one run.
cd /d "%~dp0"
echo [1/2] Full test (about 7 minutes)
start "" /wait "ZSGame.exe" -- --perf=full --perf-tag=v0.80.1
echo [2/2] Simpler light formula (about 1 minute)
if exist "override.cfg" goto done
(echo [rendering]
echo shading/overrides/force_lambert_over_burley=true)> "override.cfg"
start "" /wait "ZSGame.exe" -- --perf=quick --perf-tag=lambert
del "override.cfg"
:done
echo Done. Please send back this file: %~dp0ZSGame_perf.txt
if exist "ZSGame_perf.txt" start "" notepad "ZSGame_perf.txt"
pause
