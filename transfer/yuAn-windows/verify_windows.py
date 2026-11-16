#!/usr/bin/env python3
"""Windows（RTX 5080）第 3 轮训练包环境与数据完整性校验脚本。

检查项：
  1. Python 版本（3.10–3.12，拒绝 3.13+）与关键依赖包；
  2. PyTorch CUDA 可用性、RTX 5080 (sm_120) Conv2d 前向/反向与 torchvision CUDA NMS；
  3. 权重文件 SHA-256（yolo11n_official.pt 与对照权重 e52_best.pt）；
  4. 数据集 manifest 哈希及 4066 张图片/标签真实文件完整性（无失效链接或多余文件）；
  5. 训练计划（plan_round3.yaml）校验及 YOLO11n 推理冒烟测试。

用法：
    python verify_windows.py                  # 完整校验（要求 CUDA 可用）
    python verify_windows.py --quick          # 跳过逐张图片/标签 SHA-256，仅校验数量与存在性
    python verify_windows.py --allow-cpu      # 无 GPU 环境测试数据与配置时使用
"""
import argparse
import csv
import hashlib
import importlib
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_ULTRALYTICS = '8.4.172'
EXPECTED_MANIFEST_SHA256 = 'fd01bbb6ef395fd881c0bf2262049e9456c5fb611373dad9b1c89a9bd85ad633'
EXPECTED_E52_SHA256 = 'eb63ae9452d98a3603dc96ed42f823e6a4389e143e78563381945e317a935eca'
EXPECTED_COUNTS = {'train': 3854, 'val': 212}


def sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class Reporter:
    """Collect and print pass/warn/fail check results."""

    def __init__(self):
        self.failures = 0
        self.warnings = 0

    def ok(self, title: str, detail: str = ''):
        suffix = f' — {detail}' if detail else ''
        print(f'[PASS] {title}{suffix}')

    def warn(self, title: str, detail: str = ''):
        self.warnings += 1
        suffix = f' — {detail}' if detail else ''
        print(f'[WARN] {title}{suffix}')

    def fail(self, title: str, detail: str = ''):
        self.failures += 1
        suffix = f' — {detail}' if detail else ''
        print(f'[FAIL] {title}{suffix}')


def check_python_and_packages(rep: Reporter) -> dict:
    """Verify Python version (3.10-3.12) and required Python packages."""
    ver = sys.version_info[:2]
    ver_str = f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'
    if (3, 10) <= ver <= (3, 12):
        rep.ok('Python 版本', f'{ver_str} ({platform.system()} {platform.machine()})')
    else:
        rep.fail('Python 版本', f'{ver_str} 不在支持范围 3.10–3.12（5080 环境请用 Python 3.12）')

    loaded = {}
    required = [
        ('torch', 'torch'),
        ('torchvision', 'torchvision'),
        ('ultralytics', 'ultralytics'),
        ('yaml', 'pyyaml'),
        ('cv2', 'opencv-python'),
        ('PIL', 'pillow'),
        ('numpy', 'numpy'),
    ]
    for mod_name, pkg_name in required:
        try:
            mod = importlib.import_module(mod_name)
            loaded[mod_name] = mod
            pkg_ver = getattr(mod, '__version__', 'installed')
            if mod_name == 'ultralytics' and pkg_ver != EXPECTED_ULTRALYTICS:
                rep.warn(f'依赖包 {pkg_name}', f'当前 {pkg_ver}，项目锁定为 {EXPECTED_ULTRALYTICS}')
            else:
                rep.ok(f'依赖包 {pkg_name}', str(pkg_ver))
        except Exception as exc:
            rep.fail(f'依赖包 {pkg_name}', f'导入失败: {exc}')
    return loaded


def check_cuda(rep: Reporter, loaded: dict, allow_cpu: bool) -> str:
    """Verify CUDA availability, RTX 5080 (sm_120) Conv2d backward, and torchvision CUDA NMS."""
    torch = loaded.get('torch')
    torchvision = loaded.get('torchvision')
    if torch is None or torchvision is None:
        rep.fail('CUDA 检查', 'torch 或 torchvision 未就绪，跳过')
        return 'cpu'

    if not torch.cuda.is_available():
        msg = (f'torch {torch.__version__} CUDA 不可用。'
               '请先运行 setup_env.bat 或按 README 安装 cu128 轮子：'
               'pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128')
        if allow_cpu:
            rep.warn('CUDA 可用性', f'{msg}（已指定 --allow-cpu，继续其余检查）')
        else:
            rep.fail('CUDA 可用性', msg)
        return 'cpu'

    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    vram_gib = props.total_memory / (1024 ** 3)
    cudnn_ver = torch.backends.cudnn.version()
    rep.ok(
        'CUDA 设备',
        f'{props.name}, compute {cap[0]}.{cap[1]}, VRAM {vram_gib:.1f} GiB, '
        f'torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {cudnn_ver}',
    )

    try:
        x = torch.randn(2, 3, 64, 64, device='cuda', requires_grad=True)
        conv = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
        loss = conv(x).sum()
        loss.backward()
        torch.cuda.synchronize()
        rep.ok('CUDA Conv2d 前向/反向核函数', f'sm_{cap[0]}{cap[1]} 执行通过')
    except Exception as exc:
        rep.fail('CUDA Conv2d 前向/反向核函数', f'执行失败（可能是 PyTorch 版本不支持 sm_120）: {exc}')
        return 'cpu'

    try:
        boxes = torch.tensor([[0.0, 0.0, 20.0, 20.0], [1.0, 1.0, 21.0, 21.0]], device='cuda')
        scores = torch.tensor([0.9, 0.8], device='cuda')
        keep = torchvision.ops.nms(boxes, scores, 0.5)
        torch.cuda.synchronize()
        if keep.numel() != 1:
            raise RuntimeError(f'意外的 NMS 输出数量: {keep.tolist()}')
        rep.ok('torchvision CUDA NMS', '执行通过')
    except Exception as exc:
        rep.fail('torchvision CUDA NMS', f'执行失败（torch 与 torchvision CUDA 版本可能不匹配）: {exc}')
        return 'cpu'

    return 'cuda:0'


def check_weights(rep: Reporter):
    """Verify reference weight file e52_best.pt if present."""
    e52 = HERE / 'weights' / 'e52_best.pt'
    if not e52.is_file():
        rep.warn('对照权重 e52_best.pt', f'未找到 {e52}（不影响第 3 轮训练，但缺少对照模型）')
        return
    got = sha256(e52)
    if got == EXPECTED_E52_SHA256:
        rep.ok('对照权重 e52_best.pt', f'sha256 {got[:12]}...')
    else:
        rep.fail('对照权重 e52_best.pt', f'哈希不符: {got[:12]} != {EXPECTED_E52_SHA256[:12]}')


def check_dataset(rep: Reporter, dataset_dir: Path, quick: bool):
    """Verify dataset manifest, file counts, non-symlink files, and SHA-256 digests."""
    manifest = dataset_dir / 'manifest.csv'
    if not manifest.is_file():
        rep.fail('数据集 manifest.csv', f'不存在: {manifest}')
        return

    manifest_hash = sha256(manifest)
    if dataset_dir.resolve() == (HERE / 'dataset').resolve() and manifest_hash != EXPECTED_MANIFEST_SHA256:
        rep.fail('数据集 manifest.csv 哈希', f'{manifest_hash[:12]} != {EXPECTED_MANIFEST_SHA256[:12]}')
    else:
        rep.ok('数据集 manifest.csv', f'sha256 {manifest_hash[:12]}...')

    with open(manifest, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    counts = {}
    expected_files = {'images': set(), 'labels': set()}
    missing = []
    symlinks = []
    mismatches = []

    for row in rows:
        split = row['split']
        counts[split] = counts.get(split, 0) + 1
        img_path = dataset_dir / row['image']
        lbl_path = dataset_dir / row['label']
        expected_files['images'].add(img_path.resolve())
        expected_files['labels'].add(lbl_path.resolve())

        for p, expected_hash in ((img_path, row['image_sha256']), (lbl_path, row['label_sha256'])):
            if not p.is_file():
                missing.append(str(p.relative_to(dataset_dir)))
                continue
            if p.is_symlink():
                symlinks.append(str(p.relative_to(dataset_dir)))
            if not quick and sha256(p) != expected_hash:
                mismatches.append(str(p.relative_to(dataset_dir)))

    if counts == EXPECTED_COUNTS:
        rep.ok('数据集样本数', f'train={counts["train"]}, val={counts["val"]}')
    else:
        rep.warn('数据集样本数', f'当前 {counts}，第 3 轮标准为 {EXPECTED_COUNTS}')

    if missing:
        rep.fail('数据集文件存在性', f'缺失 {len(missing)} 个文件，例如 {missing[:3]}')
    else:
        rep.ok('数据集文件存在性', f'全部 {len(rows)} 组图片与标签存在')

    if symlinks:
        rep.fail('数据集实体文件检查', f'发现 {len(symlinks)} 个软链接（Windows 解压后可能失效），例如 {symlinks[:3]}')
    else:
        rep.ok('数据集实体文件检查', '均为真实文件，无软链接')

    if not quick:
        if mismatches:
            rep.fail('数据集逐文件 SHA-256', f'{len(mismatches)} 个文件哈希不符，例如 {mismatches[:3]}')
        else:
            rep.ok('数据集逐文件 SHA-256', f'全部 {len(rows) * 2} 个图片/标签哈希一致')

    extra = []
    for split in counts:
        for kind, suffix in (('images', '.jpg'), ('labels', '.txt')):
            folder = dataset_dir / kind / split
            if folder.is_dir():
                for p in folder.iterdir():
                    if p.is_file() and p.suffix.lower() == suffix and p.resolve() not in expected_files[kind]:
                        extra.append(str(p.relative_to(dataset_dir)))
    if extra:
        rep.warn('数据集多余文件', f'发现 {len(extra)} 个未在 manifest 中的文件，例如 {extra[:3]}')


def check_plan_and_smoke(rep: Reporter, loaded: dict, plan_path: Path, device: str):
    """Validate training plan with train_windows.load_plan and run one YOLO forward pass."""
    if 'yaml' not in loaded or 'ultralytics' not in loaded:
        rep.fail('训练计划与 YOLO 冒烟', '缺少 pyyaml 或 ultralytics，跳过')
        return None

    yaml = loaded['yaml']
    sys.path.insert(0, str(HERE))
    try:
        import train_windows
        raw_plan = yaml.safe_load(plan_path.read_text(encoding='utf-8'))
        data_cfg = train_windows.resolve(raw_plan['data']) if isinstance(raw_plan, dict) and 'data' in raw_plan else None
        resolved_candidate = data_cfg.with_name('data.resolved.yaml') if data_cfg else None
        had_resolved = bool(resolved_candidate and resolved_candidate.exists())
        plan, resolved = train_windows.load_plan(plan_path.resolve())
        resolved_yaml = Path(resolved['data'])
    except Exception as exc:
        rep.fail('训练计划校验', f'{plan_path.name}: {exc}')
        return None

    run_dir = Path(resolved['run_dir'])
    if run_dir.exists():
        rep.fail('运行目录检查', f'运行目录已存在（训练会拒绝覆盖）: {run_dir}')
    else:
        rep.ok(
            '训练计划校验',
            f'name={plan["name"]}, 起点权重={Path(resolved["model"]).name} ({resolved["model_sha256"][:12]}...)',
        )

    dataset_dir = Path(resolved['data']).parent
    try:
        YOLO = loaded['ultralytics'].YOLO
        numpy = loaded.get('numpy')
        sample = next((dataset_dir / 'images' / 'val').glob('*.jpg'), None)
        source = str(sample) if sample is not None else numpy.zeros((640, 640, 3), dtype=numpy.uint8)
        model = YOLO(resolved['model'])
        model.predict(source=source, imgsz=int(plan.get('imgsz', 640)), device=device, verbose=False)
        rep.ok('YOLO11n 推理冒烟测试', f'device={device}, 输入={Path(source).name if sample else "dummy"}')
    except Exception as exc:
        rep.fail('YOLO11n 推理冒烟测试', f'执行失败: {exc}')
    finally:
        if not had_resolved and resolved_yaml.exists():
            resolved_yaml.unlink()

    return dataset_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', type=Path, default=HERE / 'plan_round3.yaml',
                        help='要校验的训练计划 YAML（默认 plan_round3.yaml）')
    parser.add_argument('--quick', action='store_true',
                        help='跳过 4066 组图片/标签逐文件 SHA-256（仍校验 manifest 与权重哈希）')
    parser.add_argument('--allow-cpu', action='store_true',
                        help='允许在无 CUDA 环境完成校验（CUDA 不可用只报 WARN）')
    args = parser.parse_args()

    rep = Reporter()
    print(f'=== 驭安第 3 轮训练环境校验 ({HERE}) ===')
    loaded = check_python_and_packages(rep)
    device = check_cuda(rep, loaded, allow_cpu=args.allow_cpu)
    check_weights(rep)
    dataset_dir = check_plan_and_smoke(rep, loaded, args.plan, device=device)
    if dataset_dir is not None:
        check_dataset(rep, dataset_dir, quick=args.quick)
    elif (HERE / 'dataset').is_dir():
        check_dataset(rep, HERE / 'dataset', quick=args.quick)

    print(f'=== 校验汇总：{rep.failures} 失败, {rep.warnings} 警告 ===')
    if rep.failures == 0:
        note = f'（含 {rep.warnings} 条警告）' if rep.warnings else ''
        print(f'校验通过{note}，可执行：python train_windows.py --plan {args.plan.name}')
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
