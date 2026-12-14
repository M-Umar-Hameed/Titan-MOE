@echo off
rem Builds llama-server and test-backend-ops for cc 5.0, 5.2, 6.0 and 6.1 into standalone\bin (needs the patched src\llama.cpp from build.cmd).
setlocal
set "ROOT=%~dp0..\"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;C:\Program Files\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
set "HF_UI_VERSION=b13171"
cd /d "%ROOT%src\llama.cpp" || exit /b 1
cmake -B build-dist -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=50;52;60;61" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON || exit /b 1
cmake --build build-dist --config Release -j 8 --target llama-server test-backend-ops || exit /b 1
if not exist "%~dp0bin" mkdir "%~dp0bin"
copy /y build-dist\bin\*.exe "%~dp0bin\" >nul
copy /y build-dist\bin\*.dll "%~dp0bin\" >nul
copy /y "%CUDA_PATH%\bin\cudart64_12.dll" "%~dp0bin\" >nul
copy /y "%CUDA_PATH%\bin\cublas64_12.dll" "%~dp0bin\" >nul
copy /y "%CUDA_PATH%\bin\cublasLt64_12.dll" "%~dp0bin\" >nul
copy /y "%ROOT%planner\gate.mjs" "%~dp0" >nul
mkdir "%~dp0bench" 2>nul
copy /y "%ROOT%bench\*.mjs" "%~dp0bench\" >nul
echo DIST OK
