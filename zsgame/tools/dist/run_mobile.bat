@echo off
rem Mobile renderer (lighter). Use this if the default is slow.
cd /d "%~dp0"
start "" "ZSGame.exe" --rendering-method mobile
