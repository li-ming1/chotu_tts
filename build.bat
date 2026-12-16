@echo off
rem Build chotu_tts.exe from the single translation unit src\chotu_tts.c.
rem
rem No import libraries are needed: onnxruntime.dll and espeak-ng.dll are
rem resolved at runtime with LoadLibraryA + GetProcAddress, so only the
rem headers in include\ have to be present. shell32.lib (CommandLineToArgvW, used
rem to get UTF-8 argv), winmm.lib (waveOut, used by --play) and ws2_32.lib
rem (TCP, used by --serve) are the exceptions.
rem
rem Toolchain: gcc if it is on PATH, else MSVC (cl on PATH, %VCVARS%, or a
rem vcvars64.bat found under C/D/E:\Program Files).  Both give the same exe.
rem   gcc:  -static links the CRT in, so the exe only imports kernel32/ucrt/shell32
rem   msvc: /MT does the same, /utf-8 keeps the IPA literals intact
setlocal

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
echo   gcc : add D:\msys64\ucrt64\bin to PATH
echo   MSVC: open a "x64 Native Tools Command Prompt", or set VCVARS to the
echo         vcvars64.bat path, e.g.
echo           set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
exit /b 1

:gcc
rem The "_Check_return_ redefined" warnings come from onnxruntime_c_api.h
rem redefining SAL macros that mingw's sal.h already defines. Harmless.
gcc -O2 -std=c11 -Wall -Wextra -static -Iinclude -o chotu_tts.exe src\chotu_tts.c -lwinmm -lws2_32
goto :check

:msvc
cl /nologo /std:c11 /O2 /MT /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude ^
   src\chotu_tts.c /link /OUT:chotu_tts.exe shell32.lib winmm.lib ws2_32.lib
del /q *.obj 2>nul
goto :check

:check
if errorlevel 1 exit /b 1
echo.
echo built: chotu_tts.exe   (needs, next to it:)
echo   onnxruntime.dll  chotu_tts_v0_3_int8_mm.onnx  vocab.json  af_heart.bin (+7 more voices)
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
