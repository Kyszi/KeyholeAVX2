@echo off
rem Keyhole without its window, from a terminal (app/cli.mjs, docs/other-tools.md): keyhole-cli list, pull NAME, serve NAME.
setlocal
set "node=node"
if exist "%~dp0runtime\node.exe" set "node=%~dp0runtime\node.exe"
rem A goto to no label ends this file before the command runs: else a Ctrl+C there would end in cmd's question whether to terminate the batch job.
endlocal & goto #_undefined_# 2>nul || "%node%" "%~dp0app\cli.mjs" %*
