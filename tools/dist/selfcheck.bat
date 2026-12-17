@echo off
cd /d "%~dp0"
echo Running self check (up to 25 seconds)...
"ZSGame.console.exe" -- --selfcheck
echo.
echo Saved to: %APPDATA%\Godot\app_userdata\ZSGame\selfcheck.txt
pause
