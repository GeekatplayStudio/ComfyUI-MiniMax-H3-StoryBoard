@echo off
rem Download all MiniMax H3 models for the Geekatplay Storyboard pack.
rem Uses the ComfyUI embedded Python if present, otherwise system python.
setlocal
set SCRIPT=%~dp0download_models.py
set EMBEDDED=%~dp0..\..\..\python_embeded\python.exe

if exist "%EMBEDDED%" (
    "%EMBEDDED%" "%SCRIPT%" %*
) else (
    python "%SCRIPT%" %*
)
pause
