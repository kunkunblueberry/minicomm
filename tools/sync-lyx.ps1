param([switch]$Build)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $project
try {
    New-Item -ItemType Directory -Force build | Out-Null
    $archive = "source-$([Guid]::NewGuid().ToString('N')).tar"
    $candidates = @(
        '.gitignore', 'AGENTS.md', 'README.md', 'ROADMAP.md',
        'CMakeLists.txt', 'cmake', 'include', 'src', 'tests', 'benchmarks', 'tools'
    )
    $paths = @($candidates | Where-Object { Test-Path -LiteralPath $_ })
    tar -cf "build/$archive" @paths
    if ($LASTEXITCODE) { throw 'Could not package local source.' }

    ssh -n lyx 'mkdir -p ~/kun/minicomm/.sync'
    if ($LASTEXITCODE) { throw 'Could not create remote sync directory on lyx.' }
    scp "build/$archive" "lyx:kun/minicomm/.sync/$archive"
    if ($LASTEXITCODE) { throw 'Could not upload local source to lyx.' }
    ssh -n lyx "cd ~/kun/minicomm && rm -rf cmake include src tests benchmarks tools CMakeLists.txt AGENTS.md README.md ROADMAP.md && tar -xf .sync/$archive && rm -- .sync/$archive"
    if ($LASTEXITCODE) { throw 'Could not unpack source on lyx.' }

    if ($Build) {
        ssh -n lyx 'cd ~/kun/minicomm && /root/kun/glminfer/.deps/cmake/bin/cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.4/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release && /root/kun/glminfer/.deps/cmake/bin/cmake --build build -j 8'
        if ($LASTEXITCODE) { throw 'lyx build failed.' }
    }
} finally {
    if ($archive -and (Test-Path -LiteralPath "build/$archive")) {
        Remove-Item -LiteralPath "build/$archive"
    }
    Pop-Location
}
