@echo off
rem OpenGL compatibility renderer. Use this only if the game does not start.
cd /d "%~dp0"
start "" "ZSGame.exe" --rendering-method gl_compatibility
