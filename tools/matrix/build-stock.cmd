@echo off
rem Stock llama.cpp at the pin (no patches) for the model matrix comparison: src\llama.cpp-stock (git worktree of src\llama.cpp at 88405c1af).
setlocal
set "ROOT=%~dp0..\..\"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;C:\Program Files\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cd /d "%ROOT%src\llama.cpp-stock" || exit /b 1
set "HF_UI_VERSION=b13171"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON || exit /b 1
cmake --build build --config Release -j %1 --target llama-server test-backend-ops || exit /b 1
echo BUILD OK
