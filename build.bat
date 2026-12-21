@echo off
rem build.bat builds the CLI. build.bat engine_test builds the replay harness.
rem
rem The C engine uses model.weights. Only the optional text front end
rem loads espeak-ng.dll. Link Win32 APIs for argv, playback and TCP.
rem
rem Toolchain: gcc if it is on PATH, else MSVC (cl on PATH, %VCVARS%, or a
rem vcvars64.bat found under C/D/E:\Program Files).
rem   gcc:  -static links the CRT in, so the exe only imports kernel32/ucrt/shell32
rem   msvc: /MT does the same, /utf-8 keeps the IPA literals intact
setlocal
cd /d "%~dp0" || exit /b 1
if /i "%~1"=="clean" goto :clean
set "target=chotu_tts"
if /i "%~1"=="engine_test" set "target=engine_test"
set "sources=src\%target%.c src\engine.c src\model_plan.c"

where gcc >nul 2>nul
if not errorlevel 1 goto :gcc

where cl >nul 2>nul
if not errorlevel 1 goto :msvc

if defined VCVARS call "%VCVARS%" >nul 2>nul
where cl >nul 2>nul
if not errorlevel 1 goto :msvc

call :find_vcvars
if defined VCV call "%VCV%" >nul 2>nul
where cl >nul 2>nul
if not errorlevel 1 goto :msvc

echo build.bat: found neither gcc nor cl.
echo   gcc : add the MinGW-w64 bin directory to PATH
echo   MSVC: open a "x64 Native Tools Command Prompt", or set VCVARS to the
echo         vcvars64.bat path, e.g.
echo           set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
exit /b 1

:gcc
rem Keep scalar mul/add separate to match the explicit SIMD kernels.
gcc -O3 -std=c11 -Wall -Wextra -ffp-contract=off -static -Iinclude -o %target%.exe %sources% -lwinmm -lws2_32
goto :check

:msvc
cl /nologo /std:c11 /O2 /MT /utf-8 /fp:precise /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
   %sources% /link /OUT:%target%.exe shell32.lib winmm.lib ws2_32.lib
goto :check

:check
if errorlevel 1 exit /b 1
echo.
echo built: %target%.exe
if "%target%"=="engine_test" exit /b 0
echo   vocab.json  af_heart.bin (+7 more voices)
echo   model.weights
echo   espeak-ng.dll  espeak-ng-data\        (only for plain text, not --ipa)
echo run  : chotu_tts.exe "hello world" -o hello.wav
exit /b 0

:find_vcvars
for %%d in (C D E) do (
    if exist "%%d:\Program Files\VC\Auxiliary\Build\vcvars64.bat" set "VCV=%%d:\Program Files\VC\Auxiliary\Build\vcvars64.bat"
    for %%e in (Enterprise Professional Community BuildTools) do (
        if exist "%%d:\Program Files\Microsoft Visual Studio\2022\%%e\VC\Auxiliary\Build\vcvars64.bat" set "VCV=%%d:\Program Files\Microsoft Visual Studio\2022\%%e\VC\Auxiliary\Build\vcvars64.bat"
    )
)
exit /b 0

:clean
for %%f in (*.exe *.obj *.o *.wav _dbg.txt _dump.bin) do if exist "%%f" del /q "%%f"
for %%f in (tools\_feed.bin tools\_feed.txt tools\_expect.bin tools\_expect.txt tools\_ref.npz) do if exist "%%f" del /q "%%f"
for /d %%d in (tools\__pycache__) do if exist "%%d" rmdir /s /q "%%d"
echo cleaned build and generated test outputs
exit /b 0
