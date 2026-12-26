@echo off
setlocal
if "%~1"=="" (
  echo Drop one video on this file to add estimated gaze to the reflections.
  pause
  exit /b 2
)
set "source=%~f1"
pushd "%~dp0" || exit /b 1
set "python=.venv-gaze\Scripts\python.exe"
if not exist "%python%" set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
  echo Follow the setup instructions in docs\gaze.md.
  popd
  pause
  exit /b 1
)
set "models="
if exist face_landmarker.task set "models=--gaze-model face_landmarker.task --gaze-calibration fit.json"
if exist fit.json set "models=--gaze-model face_landmarker.task --gaze-calibration fit.json"
"%python%" -B -m eyepov "%source%" --gaze %models%
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
