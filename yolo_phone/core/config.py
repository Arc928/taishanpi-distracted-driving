"""Single source of truth for the currently active dataset, weights and threshold.

Values live in config/current.yaml; this module only loads and validates them.
"""
import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

from .paths import BASE

CONFIG = BASE / 'config' / 'current.yaml'
REQUIRED = ('imgsz', 'nms_iou', 'dataset', 'weights', 'confidence')
ENGINES = ('e2e', 'scenario_c')
SCENARIO_C_REQUIRED = ('dataset', 'phone_weights', 'pose_weights', 'confidence')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def load(path=CONFIG):
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise ValueError(f'{path}: 缺少配置项 {missing}')
    if data['imgsz'] != 640:
        raise ValueError(f'{path}: 训练与推理尺寸固定为 640')
    if not 0.1 <= float(data['confidence']) <= 0.95:
        raise ValueError(f'{path}: confidence 须在 0.1 到 0.95 之间')
    if not {'path', 'sha256'} <= set(data['weights']):
        raise ValueError(f'{path}: weights 须包含 path 与 sha256')
    if 'default_engine' in data:
        engine = data['default_engine']
        if engine not in ENGINES:
            raise ValueError(f'{path}: default_engine 须为 {list(ENGINES)}')
        if engine == 'scenario_c' and 'scenario_c' not in data:
            raise ValueError(f'{path}: default_engine 为 scenario_c 时必须提供 scenario_c 配置')
    if 'scenario_c' in data:
        sc = data['scenario_c']
        if not isinstance(sc, dict):
            raise ValueError(f'{path}: scenario_c 须为映射')
        sc_missing = [k for k in SCENARIO_C_REQUIRED if k not in sc]
        if sc_missing:
            raise ValueError(f'{path}: scenario_c 缺少配置项 {sc_missing}')
        if not 0.1 <= float(sc['confidence']) <= 0.95:
            raise ValueError(f'{path}: scenario_c.confidence 须在 0.1 到 0.95 之间')
        for key in ('phone_weights', 'pose_weights'):
            if not isinstance(sc[key], dict) or not {'path', 'sha256'} <= set(sc[key]):
                raise ValueError(f'{path}: scenario_c.{key} 须包含 path 与 sha256')
    if 'face_dms' in data and data['face_dms'] is not None:
        fd = data['face_dms']
        if not isinstance(fd, dict):
            raise ValueError(f'{path}: face_dms 须为映射')
        for key in ('face_det_onnx', 'face_lmk_onnx'):
            if key not in fd or not isinstance(fd[key], dict) or not {'path', 'sha256'} <= set(fd[key]):
                raise ValueError(f'{path}: face_dms.{key} 须包含 path 与 sha256')
        if 'face_conf' in fd and not 0.1 <= float(fd['face_conf']) <= 0.95:
            raise ValueError(f'{path}: face_dms.face_conf 须在 0.1 到 0.95 之间')
        if 'face_interval' in fd and int(fd['face_interval']) < 1:
            raise ValueError(f'{path}: face_dms.face_interval 须 >= 1')
    return data


def _resolve_verified_weights(entry, label, verify=True):
    path = BASE / entry['path']
    if not path.is_file():
        raise FileNotFoundError(f'{label}不存在: {path}')
    if verify and sha256(path) != entry['sha256']:
        raise ValueError(f'{label}哈希与 config/current.yaml 不一致: {path}')
    return path


def dataset_path():
    """data.yaml of the current training set, located through config/datasets.yaml."""
    from . import registry
    dataset_id = load()['dataset']
    if registry.entry(dataset_id)['kind'] != 'training_set':
        raise ValueError(f'当前数据集 {dataset_id} 不是 training_set')
    return registry.path(dataset_id) / 'data.yaml'


def weights_path(verify=True):
    """Return the active weights; with verify, refuse a file whose hash differs from the config."""
    return _resolve_verified_weights(load()['weights'], '当前权重', verify=verify)


def confidence():
    return float(load()['confidence'])


def imgsz():
    return int(load()['imgsz'])


def nms_iou():
    return float(load()['nms_iou'])


def default_engine(path=CONFIG):
    return str(load(path).get('default_engine', 'e2e'))


def scenario_c(path=CONFIG):
    return load(path).get('scenario_c')


def _require_scenario_c(path=CONFIG):
    sc = scenario_c(path)
    if sc is None:
        raise ValueError(f'{path}: 未配置 scenario_c')
    return sc


def scenario_c_dataset_path(path=CONFIG):
    """data.yaml of the Scenario C single-class phone training set."""
    from . import registry
    dataset_id = _require_scenario_c(path)['dataset']
    if registry.entry(dataset_id)['kind'] != 'phone_training_set':
        raise ValueError(f'场景 C 数据集 {dataset_id} 不是 phone_training_set')
    return registry.path(dataset_id) / 'data.yaml'


def scenario_c_phone_weights(verify=True, path=CONFIG):
    return _resolve_verified_weights(_require_scenario_c(path)['phone_weights'], '场景 C 手机权重', verify=verify)


def scenario_c_pose_weights(verify=True, path=CONFIG):
    return _resolve_verified_weights(_require_scenario_c(path)['pose_weights'], '场景 C 姿态权重', verify=verify)


def scenario_c_confidence(path=CONFIG):
    return float(_require_scenario_c(path)['confidence'])


def face_dms(path=CONFIG):
    return load(path).get('face_dms')


def _require_face_dms(path=CONFIG):
    fd = face_dms(path)
    if fd is None:
        raise ValueError(f'{path}: 未配置 face_dms')
    return fd


def face_dms_enabled(path=CONFIG):
    fd = face_dms(path)
    return bool(fd and fd.get('enabled', True))


def face_dms_det_onnx(verify=True, path=CONFIG):
    return _resolve_verified_weights(_require_face_dms(path)['face_det_onnx'], '人脸检测模型', verify=verify)


def face_dms_lmk_onnx(verify=True, path=CONFIG):
    return _resolve_verified_weights(_require_face_dms(path)['face_lmk_onnx'], '人脸关键点模型', verify=verify)


def face_dms_conf(path=CONFIG):
    return float(_require_face_dms(path).get('face_conf', 0.50))


def face_dms_interval(path=CONFIG):
    return int(_require_face_dms(path).get('face_interval', 2))
