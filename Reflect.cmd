@echo off
setlocal
if "%~1"=="" (
  echo Drag one video onto this file or run Reflect.cmd "C:\path\video.mov"
  pause
  exit /b 2
)
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Please follow the setup instructions in README.md.
  pause
  exit /b 1
)
set "source=%~f1"
pushd "%~dp0"
".venv\Scripts\python.exe" -B -m eyepov "%source%"
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
