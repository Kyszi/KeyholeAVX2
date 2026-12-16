@echo off
rem Keyhole without its window, from a terminal (app/cli.mjs, docs/other-tools.md): keyhole-cli list, pull NAME, serve NAME.
if exist "%~dp0runtime\node.exe" ("%~dp0runtime\node.exe" "%~dp0app\cli.mjs" %*) else (node "%~dp0app\cli.mjs" %*)
