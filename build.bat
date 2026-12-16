@echo off
rem Build chotu_tts.exe from the single translation unit src\chotu_tts.c.
rem
rem No import libraries are needed: onnxruntime.dll and espeak-ng.dll are
rem resolved at runtime with LoadLibraryA + GetProcAddress, so only the
rem headers in include\ have to be present.
rem
rem -static  -> the mingw CRT/libgcc are linked in, so the exe only imports
rem             kernel32/ucrt/shell32 and runs on any Windows 10+.
rem
rem The "_Check_return_ redefined" lines come from SAL macros that mingw
rem already defines before onnxruntime_c_api.h redefines them. Harmless.
setlocal

where gcc >nul 2>nul
if errorlevel 1 (
    echo build.bat: gcc not on PATH.  Add D:\msys64\ucrt64\bin, or build with MSVC:
    echo   cl /nologo /std:c11 /O2 /MT /utf-8 /D_CRT_SECURE_NO_WARNINGS /Iinclude src\chotu_tts.c /link /OUT:chotu_tts.exe
    exit /b 1
)

gcc -O2 -std=c11 -Wall -Wextra -static -Iinclude -o chotu_tts.exe src\chotu_tts.c
if errorlevel 1 exit /b 1

echo.
echo built: chotu_tts.exe   (needs, next to it:)
echo   onnxruntime.dll  chotu_tts_v0_3_int8_mm.onnx  vocab.json  af_heart.bin
echo   espeak-ng.dll  espeak-ng-data\        (only for plain text, not --ipa)
echo run  : chotu_tts.exe "hello world" -o hello.wav
