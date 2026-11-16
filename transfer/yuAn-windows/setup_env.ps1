<#
.SYNOPSIS
    配置 Windows (RTX 5080) 第 3 轮 YOLO11n 训练虚拟环境并运行全套校验。
.DESCRIPTION
    1. 自动查找兼容的 Python 3.10-3.12（拒绝 3.13+ 与 Windows Store 空壳）。
    2. 创建或复用 .venv，先安装 CUDA 版 PyTorch + torchvision（默认 cu128，适配 5080 sm_120）。
    3. 验证 CUDA 可用后再安装 ultralytics==8.4.172，并再次确认 torch 未被替换成 CPU 版。
    4. 自动运行 verify_windows.py 与 train_windows.py --dry-run。
.EXAMPLE
    .\setup_env.ps1
    .\setup_env.ps1 -Recreate
    .\setup_env.ps1 -TorchIndexUrl https://download.pytorch.org/whl/cu128 -PyPIIndexUrl https://pypi.tuna.tsinghua.edu.cn/simple
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128",
    [string]$PyPIIndexUrl = "",
    [switch]$Recreate,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Probe {
    param(
        [string]$Exe,
        [string[]]$ArgList
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $Exe @ArgList 2>$null
        $code = $LASTEXITCODE
    } catch {
        return [pscustomobject]@{ Code = 1; Output = "" }
    } finally {
        $ErrorActionPreference = $prev
    }
    $text = ($out | Out-String).Trim()
    return [pscustomobject]@{ Code = $code; Output = $text }
}

function Test-PythonCandidate {
    param([string[]]$CmdParts)
    $exe = $CmdParts[0]
    $prefixArgs = @()
    if ($CmdParts.Length -gt 1) {
        $prefixArgs = $CmdParts[1..($CmdParts.Length - 1)]
    }
    $probeArgs = $prefixArgs + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}|{sys.executable}')")
    $res = Invoke-Probe -Exe $exe -ArgList $probeArgs
    if ($res.Code -ne 0 -or -not $res.Output) {
        return $null
    }
    $parts = ($res.Output -split "\|", 2)
    if ($parts.Length -ne 2) {
        return $null
    }
    $ver = [version]$parts[0]
    $resolvedExe = $parts[1]
    if ($ver -ge [version]"3.10" -and $ver -le [version]"3.12") {
        return [pscustomobject]@{
            Exe = $resolvedExe
            Version = $parts[0]
        }
    }
    Write-Warning "跳过不兼容的 Python $($parts[0]): $resolvedExe（要求 3.10-3.12，不要用 3.13）"
    return $null
}

function Find-Python {
    param([string]$Requested)
    if ($Requested) {
        $parts = @($Requested -split "\s+")
        $found = Test-PythonCandidate -CmdParts $parts
        if (-not $found) {
            throw "指定的 Python 不可用或不满足 3.10-3.12 要求: $Requested"
        }
        return $found
    }

    $candidates = @(
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("python"),
        @("python3")
    )
    foreach ($cand in $candidates) {
        $found = Test-PythonCandidate -CmdParts $cand
        if ($found) {
            return $found
        }
    }
    throw "未找到 Python 3.10-3.12。请先安装 Python 3.12（https://www.python.org/downloads/release/python-3129/），安装时勾选 Add python.exe to PATH。"
}

function Invoke-Checked {
    param(
        [string]$Exe,
        [string[]]$ArgList,
        [string]$FailMessage
    )
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "$FailMessage（退出码 $LASTEXITCODE）"
    }
}

Write-Host "=== [1/6] 检查 Python 与 GPU 驱动 ===" -ForegroundColor Cyan
$pyInfo = Find-Python -Requested $Python
Write-Host "使用 Python $($pyInfo.Version): $($pyInfo.Exe)"

if (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue) {
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} else {
    Write-Warning "未检测到 nvidia-smi；若本机确有 RTX 5080，请确认 NVIDIA 驱动已安装。"
}

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

Write-Host "`n=== [2/6] 创建或复用虚拟环境 (.venv) ===" -ForegroundColor Cyan
if ($Recreate -and (Test-Path $venvDir)) {
    Write-Host "按 -Recreate 删除旧虚拟环境..."
    Remove-Item -Recurse -Force $venvDir
}
if (-not (Test-Path $venvPython)) {
    Invoke-Checked -Exe $pyInfo.Exe -ArgList @("-m", "venv", $venvDir) -FailMessage "创建 .venv 失败"
} else {
    Write-Host "复用现有 .venv（如需重建请加 -Recreate）"
}

Write-Host "`n=== [3/6] 升级 pip ===" -ForegroundColor Cyan
Invoke-Checked -Exe $venvPython -ArgList @("-m", "pip", "install", "--upgrade", "pip") -FailMessage "升级 pip 失败"

Write-Host "`n=== [4/6] 安装 CUDA 版 PyTorch 与 torchvision ===" -ForegroundColor Cyan
$cudaProbe = Invoke-Probe -Exe $venvPython -ArgList @("-c", "import sys, torch, torchvision; sys.exit(0 if torch.cuda.is_available() else 1)")
$needTorchInstall = ($cudaProbe.Code -ne 0) -or $Recreate
if (-not $needTorchInstall) {
    Write-Host "检测到 .venv 中已安装可用的 CUDA 版 torch/torchvision，跳过重装。"
} else {
    $pipTorchArgs = @("-m", "pip", "install", "--upgrade", "--force-reinstall", "torch", "torchvision", "--index-url", $TorchIndexUrl)
    Invoke-Checked -Exe $venvPython -ArgList $pipTorchArgs -FailMessage "安装 CUDA 版 PyTorch 失败（可尝试更换 -TorchIndexUrl）"
}

Invoke-Checked -Exe $venvPython -ArgList @("-c", "import torch; assert torch.cuda.is_available(), f'CUDA 不可用 (torch {torch.__version__})'; print('CUDA OK:', torch.cuda.get_device_name(0), torch.__version__)") -FailMessage "PyTorch CUDA 校验未通过"

Write-Host "`n=== [5/6] 安装 ultralytics==8.4.172 ===" -ForegroundColor Cyan
$pipUltraArgs = @("-m", "pip", "install", "ultralytics==8.4.172")
if ($PyPIIndexUrl) {
    $pipUltraArgs += @("-i", $PyPIIndexUrl)
}
Invoke-Checked -Exe $venvPython -ArgList $pipUltraArgs -FailMessage "安装 ultralytics 失败"

# 确认安装 ultralytics 后 CUDA torch 未被替换成 CPU 版
Invoke-Checked -Exe $venvPython -ArgList @("-c", "import torch, ultralytics; assert torch.cuda.is_available(), f'安装 ultralytics 后 CUDA 失效 (torch {torch.__version__})'; print('ultralytics OK:', ultralytics.__version__, '| torch:', torch.__version__)") -FailMessage "ultralytics 与 CUDA torch 兼容性校验失败"

if (-not $SkipVerify) {
    Write-Host "`n=== [6/6] 运行环境、数据与训练计划校验 ===" -ForegroundColor Cyan
    Invoke-Checked -Exe $venvPython -ArgList @((Join-Path $PSScriptRoot "verify_windows.py")) -FailMessage "verify_windows.py 校验未通过"
    Invoke-Checked -Exe $venvPython -ArgList @((Join-Path $PSScriptRoot "train_windows.py"), "--plan", (Join-Path $PSScriptRoot "plan_round3.yaml"), "--dry-run") -FailMessage "train_windows.py --dry-run 失败"
} else {
    Write-Host "`n=== [6/6] 已按 -SkipVerify 跳过校验 ===" -ForegroundColor Yellow
}

Write-Host "`n环境配置完成！下一步在当前目录运行正式训练：" -ForegroundColor Green
Write-Host "  .venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  python train_windows.py --plan plan_round3.yaml" -ForegroundColor White
