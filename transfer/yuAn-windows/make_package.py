#!/usr/bin/env python3
"""把第 3 轮训练集实体化（复制真实图片，不留软链接），并打包成 Windows 能直接用的目录。

项目里的 images/ 全是绝对路径软链接，指向本机 ~/Downloads —— 拷到 Windows 上会全部失效。
本脚本按 manifest 逐张复制，校验 SHA-256，再生成 Windows 相对路径版 data.yaml。

    ./.venv/bin/python transfer/yuAn-windows/make_package.py
"""
import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # 项目根
BASE = ROOT / 'yolo_phone'
SRC = BASE / 'data' / 'selftrain_multiview_targeted_round3_20261116'
OUT = Path(__file__).resolve().parent / 'dataset'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows = list(csv.DictReader(open(SRC / 'manifest.csv', encoding='utf-8-sig')))
    print(f'manifest 共 {len(rows)} 条')

    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        (OUT / sub).mkdir(parents=True)

    copied = mismatch = 0
    for i, r in enumerate(rows, 1):
        split = r['split']
        src_img = SRC / r['image']
        dst_img = OUT / 'images' / split / Path(r['image']).name
        shutil.copyfile(src_img, dst_img)          # 解引用软链接，复制真实字节

        got = sha256(dst_img)
        if got != r['image_sha256']:
            print(f'  !! 哈希不符 {r["id"]}: {got[:12]} != {r["image_sha256"][:12]}')
            mismatch += 1

        shutil.copyfile(SRC / r['label'], OUT / 'labels' / split / Path(r['label']).name)
        copied += 1
        if i % 500 == 0:
            print(f'  已处理 {i}/{len(rows)}')

    print(f'完成 {copied} 张，哈希不符 {mismatch} 张')

    # data.yaml：相对 path。Windows 上单独跑 Ultralytics 时用这份；
    # 走项目 train.py 时它会传自己的绝对路径，不受影响。
    (OUT / 'data.yaml').write_text(
        'path: .\n'
        'train: images/train\n'
        'val: images/val\n'
        'names:\n'
        '  0: texting\n'
        '  1: calling\n',
        encoding='utf-8')

    # 复制审核回执与统计，保留可追溯性
    for name in ('manifest.csv', 'summary.json', 'human_review_receipt.json',
                 'subject_splits.json', 'reviewed_json'):
        s = SRC / name
        if s.is_dir():
            shutil.copytree(s, OUT / name)
        elif s.is_file():
            shutil.copyfile(s, OUT / name)

    total = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    print(f'打包体积 {total / 1024 / 1024:.0f} MB → {OUT}')
    return 1 if mismatch else 0


if __name__ == '__main__':
    sys.exit(main())
