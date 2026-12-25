@echo off
rem qb.cmd <type without prefix> [more nvcc options]
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
if not defined OUT set "OUT=qb-%1.exe"
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_52 -use_fast_math -extended-lambda -Xptxas -v -Wno-deprecated-gpu-targets -DBT=GGML_TYPE_%1 -I F:\ai-models\titan-moe\src\llama.cpp\ggml\src\ggml-cuda -I F:\ai-models\titan-moe\src\llama.cpp\ggml\src -I F:\ai-models\titan-moe\src\llama.cpp\ggml\include %2 %3 %4 %5 q2bench.cu -o %OUT% -lcudart_static F:\ai-models\titan-moe\src\llama.cpp\build\ggml\src\ggml-base.lib
