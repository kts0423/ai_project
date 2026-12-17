@echo off
cd /d "%~dp0"
echo Running self check (about 3 seconds)...
"ZSGame.console.exe" -- --selfcheck
echo.
echo Saved to: %APPDATA%\Godot\app_userdata\ZSGame\selfcheck.txt
pause
