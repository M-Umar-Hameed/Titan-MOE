@echo off
rem incremental build of the patched llama.cpp for the GTX TITAN X
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;C:\Program Files\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d F:\ai-models\titan-moe\src\llama.cpp
set "HF_UI_VERSION=b13171"
cmake -B build -G Ninja >nul || exit /b 1
cmake --build build --config Release -j 2 --target %* || exit /b 1
echo BUILD OK
