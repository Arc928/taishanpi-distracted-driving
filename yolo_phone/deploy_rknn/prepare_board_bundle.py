#!/usr/bin/env python3
"""Package self-contained TaishanPi RK3566 Debian 13 Python runtime into transfer/taishanpi_board_app."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'transfer' / 'taishanpi_board_app')
    args = parser.parse_args()

    out_dir = args.output.resolve()
    zip_path = out_dir.with_suffix('.zip')
    if out_dir.exists():
        shutil.rmtree(out_dir)
    if zip_path.exists():
        zip_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)

    copies = [
        (HERE / 'board' / 'engine.py', out_dir / 'engine.py', False),
        (HERE / 'board' / 'run_board.py', out_dir / 'run_board.py', True),
        (HERE / 'board' / 'board_service.sh', out_dir / 'board_service.sh', True),
        (HERE / 'board' / 'benchmark_board.py', out_dir / 'benchmark_board.py', True),
        (HERE / 'board' / 'rknn_zc.py', out_dir / 'rknn_zc.py', False),
        (HERE / 'board' / 'build_rknn_zc.sh', out_dir / 'build_rknn_zc.sh', True),
        (HERE / 'board' / 'check_board.sh', out_dir / 'check_board.sh', True),
        (HERE / 'board' / 'setup_debian13.sh', out_dir / 'setup_debian13.sh', True),
        (HERE / 'board' / 'tune_npu.sh', out_dir / 'tune_npu.sh', True),
        (HERE / 'board' / 'BOARD_README.md', out_dir / 'BOARD_README.md', False),
        (HERE / 'board' / 'csrc' / 'rknn_api.h', out_dir / 'csrc' / 'rknn_api.h', False),
        (HERE / 'board' / 'csrc' / 'rknn_zc.h', out_dir / 'csrc' / 'rknn_zc.h', False),
        (HERE / 'board' / 'csrc' / 'rknn_zc.c', out_dir / 'csrc' / 'rknn_zc.c', False),
        (HERE / 'rknn_postprocess.py', out_dir / 'rknn_postprocess.py', False),
        (HERE / 'face_postprocess.py', out_dir / 'face_postprocess.py', False),
        (HERE / 'temporal.py', out_dir / 'temporal.py', False),
        (BASE / 'core' / 'scenario_c.py', out_dir / 'scenario_c.py', False),
        (BASE / 'core' / 'face_metrics.py', out_dir / 'face_metrics.py', False),
    ]
    for src, dst, executable in copies:
        if not src.is_file():
            raise FileNotFoundError(f'Missing source file: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if executable:
            dst.chmod(0o755)

    (models_dir / 'README.txt').write_text(
        'Place converted RK3566 .rknn files here from Grok Bot rknn_output/ / rknn_hybrid_output/ / rknn_face_output/:\n'
        '  - phone_v1_rk3566_i8.rknn\n'
        '  - yolo11n_pose_rk3566_hybrid.rknn (recommended cv4_head hybrid; fallback: yolo11n_pose_rk3566_fp16.rknn / yolo11n_pose_rk3566_i8.rknn)\n'
        '  - (optional Phase 4A face DMS) retinaface_mobile320_rk3566_i8.rknn + landmark_2d106_rk3566_fp16.rknn\n',
        encoding='utf-8',
    )

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob('*')):
            if file_path.is_file():
                arcname = Path(out_dir.name) / file_path.relative_to(out_dir)
                zf.write(file_path, arcname)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f'Corrupt zip entry: {bad}')

    print(f'Board app ready: {out_dir} ({zip_path.stat().st_size / 1024:.1f} KB zip: {zip_path})', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
