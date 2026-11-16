#!/usr/bin/env python3
"""驭安 YOLO11n 训练入口（Windows / CUDA 版）。

和项目里的 yolo_phone/train.py 同一套规矩，但不依赖项目包结构，解压就能跑：
  - 超参只写在 plan yaml 的 train: 块，原样传给 Ultralytics；
  - 起点权重 SHA-256 必须与计划一致，类别映射必须是 {0: texting, 1: calling}；
  - 运行目录已存在就拒绝，一个计划只跑一次；
  - 完成后写 result.json，best 轮次按 mAP50-95 最大值判断
    （与 Ultralytics 存 best.pt 的规则一致，不是 0.1·mAP50+0.9·mAP50-95）。

用法：
    python train_windows.py --plan plan_round3.yaml --dry-run   # 先校验
    python train_windows.py --plan plan_round3.yaml             # 真训练
"""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
NAMES = {0: 'texting', 1: 'calling'}
REQUIRED = ('name', 'data', 'model', 'model_sha256', 'train')
RESERVED = {'data', 'project', 'name', 'imgsz', 'model', 'resume'}


def now():
    return datetime.now().astimezone().isoformat()


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def resolve(path):
    """计划里的相对路径相对本文件所在目录。"""
    path = Path(path)
    return (path if path.is_absolute() else HERE / path).resolve()


def materialize_data_yaml(data_yaml):
    """给 Ultralytics 一份 path 为绝对路径的 data.yaml。

    Ultralytics 会把相对 path 接到它自己的 datasets 目录下，而 path='.' 是否成立还取决于
    当前工作目录 —— 换个目录运行就找不到图。所以这里生成 dataset/data.resolved.yaml，
    把 path 换成数据集目录的绝对路径。原始 data.yaml 保持不动。
    """
    data = yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
    root = data_yaml.parent.resolve()
    data['path'] = root.as_posix()      # 正斜杠：Windows 上写进 yaml 更安全
    out = data_yaml.with_name('data.resolved.yaml')
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    return out


def load_plan(path):
    plan = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    missing = [k for k in REQUIRED if k not in plan]
    if missing:
        raise ValueError(f'计划缺少字段 {missing}')

    name = str(plan['name'])
    if not name or '<' in name or '/' in name or '\\' in name:
        raise ValueError('name 须为 runs/ 下的新运行名（不能是模板占位符）')

    reserved = RESERVED & set(plan['train'])
    if reserved:
        raise ValueError(f'train 中不能出现 {sorted(reserved)}；它们由计划顶层字段或脚本决定')

    data, model = resolve(plan['data']), resolve(plan['model'])
    if not data.is_file():
        raise FileNotFoundError(f'数据集配置不存在: {data}')
    if not model.is_file():
        raise FileNotFoundError(f'起点权重不存在: {model}')

    names = yaml.safe_load(data.read_text(encoding='utf-8')).get('names')
    if names != NAMES:
        raise ValueError(f'{data}: 类别映射 {names} 与固定约定 {NAMES} 不符')
    if digest(model) != plan['model_sha256']:
        raise ValueError(f'起点权重哈希与计划不符: {model}')

    data_ready = materialize_data_yaml(data)
    run_dir = HERE / 'runs' / name
    resolved = {
        'plan': str(Path(path).resolve()),
        'run_dir': str(run_dir),
        'data': str(data_ready),
        'dataset_manifest_sha256': (digest(data.parent / 'manifest.csv')
                                    if (data.parent / 'manifest.csv').is_file() else None),
        'model': str(model),
        'model_sha256': plan['model_sha256'],
        'train_kwargs': {**plan['train'], 'data': str(data_ready),
                         'project': str(run_dir.parent), 'name': run_dir.name,
                         'imgsz': int(plan.get('imgsz', 640))},
    }
    return plan, resolved


def best_epoch(run_dir):
    """Ultralytics 8.4 存 best.pt 取 mAP50-95 的最大轮。"""
    rows = list(csv.DictReader((run_dir / 'results.csv').open(encoding='utf-8')))
    best = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']))
    return len(rows), best


def cuda_report():
    try:
        import torch
    except ImportError:
        return '!! torch 未安装'
    if torch.cuda.is_available():
        return (f'CUDA 可用：{torch.cuda.get_device_name(0)}，'
                f'torch {torch.__version__}（CUDA {torch.version.cuda}）')
    return (f'!! torch {torch.__version__} 已装但 CUDA 不可用 —— 会退回 CPU，'
            f'训练可能要几小时。按 README 第一节重装 cu128 轮子')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true', help='只校验计划并打印最终参数')
    args = parser.parse_args()

    plan, resolved = load_plan(args.plan.resolve())
    run_dir = Path(resolved['run_dir'])

    if run_dir.exists():
        raise SystemExit(f'运行目录已存在，拒绝覆盖: {run_dir}')

    print(cuda_report(), flush=True)
    if args.dry_run:
        print(json.dumps(resolved, ensure_ascii=False, indent=2))
        return

    write_json(HERE / 'resolved_plan.json', resolved)
    status = {'status': 'running', 'started_at': now(), 'pid': os.getpid(),
              'run_dir': str(run_dir), 'test_used': False, 'service_model_changed': False}
    write_json(HERE / 'status.json', status)

    try:
        from ultralytics import YOLO
        YOLO(resolved['model']).train(**resolved['train_kwargs'])
        epochs, best = best_epoch(run_dir)
        weights = run_dir / 'weights' / 'best.pt'
        write_json(HERE / 'result.json', {
            'completed_epochs': epochs,
            'best_epoch': int(best['epoch']),
            'best_rule': 'max metrics/mAP50-95(B) on val, same as Ultralytics best.pt',
            'best_validation': best,
            'best_weights': str(weights),
            'best_weights_sha256': digest(weights),
            'test_used': False})
        status.update(status='complete', finished_at=now(),
                      completed_epochs=epochs, best_epoch=int(best['epoch']))
        print(f'\n完成 {epochs} 轮，best 为第 {int(best["epoch"])} 轮')
        print(f'权重: {weights}')
    except BaseException as error:
        status.update(status='failed', finished_at=now(),
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(HERE / 'status.json', status)


if __name__ == '__main__':          # Windows 多进程 DataLoader 需要这个保护
    main()
