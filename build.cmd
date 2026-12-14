@echo off
rem Builds the pinned llama.cpp (src\llama.cpp) with the module for the GTX TITAN X (sm_52).
rem VS 2022 Build Tools compiler: CUDA 12.9's front end crashes on the VS 2026 compiler.
setlocal
set "PIN=88405c1af"
set "ROOT=%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;C:\Program Files\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
if not exist "%ROOT%src\llama.cpp\.git" (
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "%ROOT%src\llama.cpp" || exit /b 1
)
cd /d "%ROOT%src\llama.cpp"
git checkout --quiet %PIN% || exit /b 1
rem Patches stack (later ones may edit files of earlier ones): find the last one applied, apply the rest.
set "LAST="
for /f "delims=" %%P in ('dir /b /o-n "%ROOT%patches\*.patch"') do (
  if not defined LAST git apply -R --check "%ROOT%patches\%%P" 2>nul && set "LAST=%%P"
)
for /f "delims=" %%P in ('dir /b /on "%ROOT%patches\*.patch"') do (
  if "%%P" GTR "%LAST%" git apply "%ROOT%patches\%%P" || exit /b 1
)
rem Web UI assets are fetched by build number; use the release that matches the pin.
set "HF_UI_VERSION=b13171"
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON || exit /b 1
cmake --build build --config Release -j 8 --target llama-server llama-completion test-backend-ops || exit /b 1
echo BUILD OK
