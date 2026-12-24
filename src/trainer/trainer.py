# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Self-contained source for Anima_LoRA_Trainer.ipynb.

Training interface: https://github.com/kohya-ss/sd-scripts/blob/main/docs/anima_train_network.md
"""

from project_layout import training_folder
from ui_i18n import UI_LANGUAGES, ui_join, ui_config, ui_text, ui_set_language, ui_get_language, ui_pair, ui_response, ui_redact, ui_translate, ui_html

import json
import hashlib
import codecs
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from uuid import uuid4


STORAGE_ROOT = Path("/content/drive/MyDrive/loras_storage")
TEMP_MODEL_ROOT = Path("/content/anima_temporary_models")
ENGINE_REPO = "https://github.com/kohya-ss/sd-scripts"
# Anima-capable revision with Transformers 5 support.
ENGINE_REVISION = "cb70b96858477e716a2096292ab8aab433277f38"
ENGINE_DIR = Path("/content/anima-sd-scripts-" + ENGINE_REVISION[:12])
OFFICIAL_MODEL_REVISION = "f973fc41ec7545364ac9776c2440285f43ff2a30"
# SHA-256 values published by circlestone-labs/Anima at the revision above.
OFFICIAL_MODEL_SHA256 = {
    "dit": "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
    "qwen3": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    "vae": "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
}
MAX_CAPTION_BYTES = 1024 * 1024  # Per TXT, not a dataset/image-count limit.
SUPPORTED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP", "BMP")
# Supplement the exact versions in the pinned engine's requirements.txt.
# Training uses its own venv and official CUDA 12.6 PyTorch wheels.
# Colab's kernel, Python interpreter and GPU driver are not replaced.
# bitsandbytes 0.48.2 includes CUDA 13.0 binaries; 0.47.0 stops at CUDA 12.9.
DEPENDENCY_PINS = {
    "pip": "26.2.1",
    "torch": "2.13.0+cu126", "torchvision": "0.28.0+cu126",
    "transformers": "5.17.0", "accelerate": "1.15.0", "diffusers": "0.40.0",
    "huggingface_hub": "1.32.0", "safetensors": "0.8.0", "numpy": "2.2.6",
    "Pillow": "13.0.0", "bitsandbytes": "0.48.2", "tensorboard": "2.20.0",
}
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
TRAINING_ENV_DIR = Path(f"/content/anima-trainer-py{sys.version_info.major}{sys.version_info.minor}-torch2130-cu126")
MODEL_FOLDERS = {"dit": "Checkpoint", "qwen3": "CLIP", "vae": "VAE"}
ASSET_FILES = {
    "dit": "split_files/diffusion_models/anima-base-v1.0.safetensors",
    "qwen3": "split_files/text_encoders/qwen_3_06b_base.safetensors",
    "vae": "split_files/vae/qwen_image_vae.safetensors",
}
SCHEDULERS = ("constant", "cosine", "cosine_with_restarts", "constant_with_warmup", "linear", "polynomial")
PRECISIONS = ("fp16", "bf16", "fp32", "full_fp16", "full_bf16")
OPTIMIZERS = ("AdamW8bit", "AdamW", "PagedAdamW8bit", "PagedAdamW32bit", "Lion", "Lion8bit",
              "SGDNesterov", "SGDNesterov8bit", "Adafactor")
ENVIRONMENT_READY = globals().get("ENVIRONMENT_READY", False)
MODEL_DOWNLOAD_READY = None
IMAGE_ENVIRONMENT_READY = None

IMAGE_VERSION_SCRIPT = '''import sys, PIL
assert sys.prefix != sys.base_prefix, 'Image processing requires an isolated environment'
print(PIL.__version__)
'''

IMAGE_PROBE_SCRIPT = '''import json, sys
from pathlib import Path
import PIL
if sys.prefix == sys.base_prefix or PIL.__version__ != sys.argv[3]:
    raise RuntimeError('The isolated Pillow version does not match the required version')
from PIL import Image, ImageOps
request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
results = []
for path in request['paths']:
    try:
        with Image.open(path, formats=('PNG', 'JPEG', 'WEBP', 'BMP')) as image:
            if request['decode']:
                image = ImageOps.exif_transpose(image)
                image.load()
            else:
                image.verify()
            results.append(dict(width=image.width, height=image.height, error=''))
    except Exception as exc:
        results.append(dict(width=0, height=0, error=type(exc).__name__))
Path(sys.argv[2]).write_text(json.dumps(results), encoding='utf-8')
'''


def split_trigger_words(value):
    """Read comma-separated trigger tags; spaces within a tag stay intact."""
    if not isinstance(value, str) or "\n" in value or "\r" in value:
        raise ValueError(ui_text('トリガーワードは1行で入力し、複数ある場合は , で区切ってください。', 'Enter trigger words on one line, separated by commas.'))
    return list(dict.fromkeys(tag.strip() for tag in value.split(",") if tag.strip()))


@dataclass(frozen=True)
class Settings:
    project_name: str = ""
    trigger_word: str = ""
    dit_path: str = ""
    qwen3_path: str = ""
    vae_path: str = ""
    resolution: int = 1024
    shuffle_tags: bool = False
    activation_tags: int = 1
    repeats: int = 3
    epochs: int = 10
    batch_size: int = 1
    save_every_n_epochs: int = 1
    keep_only_last_n_epochs: int = 10
    network_dim: int = 16
    network_alpha: int = 8
    unet_lr: float = 5e-5
    lr_scheduler: str = "constant"
    lr_warmup_percent: float = 5.0
    lr_scheduler_num_cycles: int = 3
    lr_scheduler_power: float = 3.0
    precision: str = "fp16"
    optimizer: str = "AdamW8bit"
    optimizer_momentum: float = 0.9
    gradient_checkpointing: bool = True

    def validate(self):
        name = self.project_name
        if not name or name != name.strip() or name in (".", ".."):
            raise ValueError(ui_text('LoRA名を入力してください。前後の空白は使えません。', 'Enter a LoRA name without leading or trailing spaces.'))
        if len(name) > 80 or name.endswith(".") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
            raise ValueError(ui_text('LoRA名は80文字以内にし、パスの区切りや禁止記号を除いてください。', 'Use at most 80 characters without path separators or forbidden symbols.'))
        if name.casefold() in ('training', 'te', 'clip', 'checkpoint', 'vae', 'anima_official_models'):
            raise ValueError(ui_text('そのLoRA名は共通フォルダー用に予約されています。', 'This LoRA name is reserved for shared folders.'))
        limits = {
            "repeats": (1, 50), "epochs": (1, 10000),
            "network_dim": (1, 128), "network_alpha": (1, 128),
            "batch_size": (1, 16), "save_every_n_epochs": (1, 20),
            "keep_only_last_n_epochs": (1, 50), "activation_tags": (0, 3),
            "lr_scheduler_num_cycles": (1, 100),
        }
        for key, (low, high) in limits.items():
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(ui_text('{0} は {1}〜{2} の整数にしてください。', '{0} must be an integer between {1} and {2}.', key, low, high))
        if type(self.unet_lr) not in (int, float) or not math.isfinite(self.unet_lr) or self.unet_lr <= 0:
            raise ValueError(ui_text('学習する場合の {0} は0より大きくしてください。', '{0} must be greater than zero when training.', 'unet_lr'))
        for key in ("shuffle_tags", "gradient_checkpointing"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(ui_text('{0} はチェックボックスで指定してください。', 'Use a checkbox (boolean) for {0}.', key))
        for key, low, high in (("lr_warmup_percent", 0, 100), ("lr_scheduler_power", 0, 100)):
            value = getattr(self, key)
            if (type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high
                    or (key == "lr_scheduler_power" and value == 0)):
                raise ValueError(ui_text('{0} の範囲を確認してください（{1}〜{2}、減衰指数は0より大きい値）。', 'Check the range of {0} ({1}–{2}; decay power must be greater than zero).', key, low, high))
        choices = {
            "lr_scheduler": SCHEDULERS,
            "precision": PRECISIONS,
            "optimizer": OPTIMIZERS,
            "resolution": range(512, 1537, 64),
        }
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(ui_text('{0} の選択値を確認してください。', 'Check the selected value for {0}.', key))
        if (type(self.optimizer_momentum) not in (int, float) or not math.isfinite(self.optimizer_momentum)
                or not 0 < self.optimizer_momentum < 1):
            raise ValueError(ui_text('momentumは0より大きく1未満の数値にしてください。', 'Momentum must be greater than 0 and less than 1.'))
        split_trigger_words(self.trigger_word)


def project_paths(settings, storage_root=STORAGE_ROOT):
    settings.validate()
    root = Path(storage_root).resolve()
    training = training_folder(root, settings.project_name).resolve()
    project = (training / settings.project_name).resolve()
    if not project.is_relative_to(training) or project == training:
        raise ValueError(ui_text('プロジェクトがTrainingの外部を参照しています。', 'The project points outside the training folder.'))
    legacy = (root / settings.project_name).resolve()
    if (project/'dataset').is_dir() and (legacy/'dataset').is_dir():
        raise ValueError(ui_text('新旧両方の構成に同名のdatasetがあります。LoRA名を分けてください。', 'Both legacy and current layouts contain this dataset. Use distinct LoRA names.'))
    if (legacy/'dataset').is_dir() and not project.exists():
        project = legacy
    if not project.is_relative_to(root) or project == root:
        raise ValueError(ui_text('保存先がプロジェクトの範囲外です。', 'The destination is outside the project.'))
    paths = {"root": project, "storage_root": root}
    for name in ("dataset", "output", "logs"):
        path = (project / name).resolve()
        if not path.is_relative_to(project):
            raise ValueError(ui_text('プロジェクト内のフォルダーが外部を参照しています。', 'A project folder points outside the project.'))
        paths[name] = path
    return paths


def mount_drive():
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError(ui_text('Google Driveに接続できませんでした。もう一度接続してください。', 'Could not connect to Google Drive. Connect again.'))


def prepare_project(settings, storage_root=STORAGE_ROOT, *, create_folders=False):
    paths = project_paths(settings, storage_root)
    if type(create_folders) is not bool:
        raise ValueError(ui_text('フォルダー作成はチェックボックスで指定してください。', 'Use a boolean value for folder creation.'))
    for path in paths.values():
        if path.exists() and not path.is_dir():
            raise ValueError(ui_text('フォルダーの場所にファイルがあります：{0}', 'A file occupies a folder location: {0}', path))
    if create_folders:
        for name in ('CLIP', 'Checkpoint', 'VAE'):
            shared = (Path(storage_root).resolve()/name).resolve()
            if not shared.is_relative_to(Path(storage_root).resolve()) or shared == Path(storage_root).resolve():
                raise ValueError(ui_text('共通フォルダーが保存先の外部を参照しています。', 'A shared folder points outside the storage folder.'))
            if shared.exists() and not shared.is_dir():
                raise ValueError(ui_text('共通フォルダーの場所にファイルがあります：{0}', 'A file occupies a shared folder location: {0}', name))
        for name in ('CLIP', 'Checkpoint', 'VAE'):
            (Path(storage_root)/name).mkdir(parents=True, exist_ok=True)
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
    elif not paths["dataset"].is_dir():
        raise ValueError(ui_text('参照するdatasetが見つかりません：{0}。保存先・LoRA名を確認するか、「保存フォルダーを作成」を押してください。', 'Dataset not found: {0}. Check the storage folder and LoRA name, or click Create folders.', paths['dataset']))
    return paths


def absolute_storage_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute() or (os.name != "nt" and re.match(r"^[A-Za-z]:", str(value))):
        raise ValueError(ui_text('Colabから見える絶対パスを指定してください。例：/content/drive/MyDrive/Anima/loras_storage', 'Specify an absolute path accessible from Colab, e.g. /content/drive/MyDrive/Anima/loras_storage'))
    if path.exists() and not path.is_dir():
        raise ValueError(ui_text('loras_storage_path にはフォルダーのパスを指定してください。', 'loras_storage_path must point to a folder.'))
    return path.resolve()


def qwen_model_files(directory):
    """Validate a local Hugging Face Qwen3 directory without downloading code."""
    directory = Path(directory).resolve()

    def metadata_file(name, limit):
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("invalid TE metadata location")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("invalid TE metadata file")
        return path

    def read_metadata(name, limit):
        with metadata_file(name, limit).open("rb") as handle:
            raw = handle.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("oversize TE metadata")
        return json.loads(raw.decode("utf-8"))

    try:
        config = read_metadata("config.json", 1024 * 1024)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(ui_text('TEフォルダーの config.json を読み込めません。', 'Could not read config.json in the TE folder.')) from exc
    if not isinstance(config, dict) or config.get("model_type") != "qwen3" or config.get("hidden_size") != 1024:
        raise ValueError(ui_text('TEにはAnima用のQwen3-0.6Bモデルを指定してください。', 'Use the Qwen3-0.6B model for Anima as the TE.'))
    if any(key in ("configuration_files", "transformers_weights", "attribute_map")
           or (key.startswith("__") and key.endswith("__")) for key in config):
        raise ValueError(ui_text('TEの設定・重みを別名のファイルへ切り替える指定は使用できません。標準の config.json と model.safetensors または model.safetensors.index.json を使用してください。', 'TE settings cannot select alternate configuration or weight filenames. Use config.json and the standard model.safetensors or model.safetensors.index.json.'))
    # Keep local TE loading restricted to built-in models and attention implementations.
    def remote_code(value):
        if isinstance(value, list):
            return any(remote_code(item) for item in value)
        return isinstance(value, dict) and any(
            key == "auto_map" or (re.fullmatch(r"_?attn_implementation\w*", key) and not (
                item is None or isinstance(item, bool) or item in ("eager", "sdpa", "flash_attention_2")))
            or remote_code(item) for key, item in value.items())
    if remote_code(config):
        raise ValueError(ui_text('TEフォルダーの config.json に外部コードを読み込む設定があります。公式のQwen3を使うか、単一の .safetensors を指定してください。', 'config.json in the TE folder contains settings that load external code. Use the official Qwen3 or a single .safetensors file.'))
    try:
        metadata_file("tokenizer.json", 64 * 1024 * 1024)
    except FileNotFoundError as exc:
        raise ValueError(ui_text('TEモデルフォルダーに tokenizer.json がありません。単一の .safetensors も指定できます。', 'tokenizer.json is missing from the TE folder. You may use a single .safetensors file instead.')) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(ui_text('{0} の選択値を確認してください。', 'Check the selected value for {0}.', 'CLIP (tokenizer.json)')) from exc
    model = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    # Match Transformers' local loading order when both standard forms exist.
    if model.is_file():
        files = [model.resolve()]
    elif index.is_file():
        try:
            weight_map = read_metadata(index.name, 8 * 1024 * 1024)["weight_map"]
            if not isinstance(weight_map, dict) or not all(isinstance(name, str) for name in weight_map.values()):
                raise ValueError("invalid weight_map")
            names = set(weight_map.values())
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(ui_text('TEの分割モデル一覧を読み込めません。', 'Could not read the TE shard index.')) from exc
        files = [(directory / name).resolve() for name in sorted(names)]
    else:
        files = []
    if not files or any(not file.is_relative_to(directory) or not file.is_file()
                        or file.suffix != ".safetensors" or file.stat().st_size == 0 for file in files):
        raise ValueError(ui_text('TEモデルフォルダーの .safetensors が不足しています。', 'The TE folder is missing required .safetensors files.'))
    return files


def official_model_directory(kind, storage_root):
    root = absolute_storage_path(storage_root)
    directory = (root / MODEL_FOLDERS[kind]).resolve()
    if not directory.is_relative_to(root) or directory == root:
        raise ValueError(ui_text('公式モデルの保存先がloras_storageの外部を参照しています。', 'The official model folder points outside loras_storage.'))
    return directory


def model_selection(kind, value, storage_root=STORAGE_ROOT):
    """A blank field always selects the official repository, never nearby files."""
    if not value.strip():
        return {"path": official_model_directory(kind, storage_root) / Path(ASSET_FILES[kind]).name,
                "download": True, "source": ui_text('公式Anima（保存済みは再利用）', 'Official Anima (reuse saved weights)')}
    label = "Checkpoint" if kind == "dit" else kind
    path = Path(value.strip()).expanduser()
    if not path.is_absolute() or (os.name != "nt" and re.match(r"^[A-Za-z]:", str(value))):
        raise ValueError(ui_text('{0} にはColabから見える絶対パスを指定してください。', 'Specify an absolute path accessible from Colab for {0}.', label))
    path = path.resolve()
    if path.is_file():
        if path.suffix.lower() != ".safetensors" or path.stat().st_size == 0:
            raise ValueError(ui_text('{0} には空でない .safetensors モデルを指定してください（GGUF等は対象外）。', 'Use a nonempty .safetensors model for {0}; GGUF is not supported.', label))
        if kind == "qwen3" and path.suffix != ".safetensors":
            raise ValueError(ui_text('TEモデルの拡張子は小文字の .safetensors にしてください。', 'The TE extension must be lowercase .safetensors.'))
        return {"path": path, "download": False, "source": ui_text('指定モデル', 'Specified model')}
    if path.exists() and not path.is_dir():
        raise ValueError(ui_text('{0} のパスはモデルファイルまたはフォルダーにしてください。', 'The {0} path must point to a model file or folder.', label))
    if path.is_dir():
        if kind == "qwen3" and (path / "config.json").exists():
            qwen_model_files(path)
            return {"path": path, "download": False, "source": ui_text('指定TEモデルフォルダー', 'Specified TE folder')}
        candidates = sorted(file for file in path.iterdir() if file.is_file() and file.suffix.lower() == ".safetensors")
        if len(candidates) > 1:
            raise ValueError(ui_text('{0} フォルダーにモデルが複数あります。使うファイルのフルパスを指定してください。', 'Multiple models found in the {0} folder. Enter the full path to the desired file.', label))
        if candidates:
            selected = model_selection(kind, str(candidates[0]), storage_root)
            selected["source"] = ui_text('指定フォルダーのモデル', 'Model from specified folder')
            return selected
        if any(file.suffix.lower() in (".gguf", ".ckpt", ".pt", ".pth", ".bin") for file in path.iterdir() if file.is_file()):
            raise ValueError(ui_text('{0} フォルダーには対応する .safetensors がありません。使うモデルを確認してください。', 'No supported .safetensors found in the {0} folder. Check the model.', label))
    raise ValueError(ui_text('{0} の指定先にモデルがありません。パスを修正するか、空欄にすると公式モデルを取得します。', 'No model found at the {0} path. Correct it or leave it blank to download the official model.', label))


def model_selections(settings, storage_root):
    return {kind: model_selection(kind, getattr(settings, kind + "_path"), storage_root) for kind in ASSET_FILES}


def discover_model_paths(storage_root=STORAGE_ROOT, mydrive_root="/content/drive/MyDrive"):
    """Read common model folders only; never download or change training settings."""
    roots = list(dict.fromkeys((absolute_storage_path(storage_root), absolute_storage_path(mydrive_root))))
    candidates = {kind: [] for kind in MODEL_FOLDERS}
    searched, warnings, seen = [], [], set()
    deadline, entries, complete = time.monotonic() + 20, 0, True

    def warn(message):
        nonlocal complete
        complete = False
        warnings.append(message)

    for root in roots:
        if not root.exists():
            continue
        try:
            folders = sorted(root.iterdir(), key=lambda p: p.name.casefold())
        except OSError as exc:
            warn(ui_text('検索先を読み込めません：{0}（{1}）', 'Cannot read search folder: {0} ({1})', root, type(exc).__name__))
            continue
        for kind, folder_name in MODEL_FOLDERS.items():
            for folder in folders:
                if folder.name.casefold() != folder_name.casefold():
                    continue
                if folder.is_symlink() or not folder.is_dir():
                    warn(ui_text('検索対象のフォルダーを確認してください：{0}', 'Check the search folder: {0}', folder))
                    continue
                boundary = folder.resolve()
                if boundary in seen:
                    continue
                seen.add(boundary)
                searched.append(str(boundary))
                def walk_error(exc):
                    warn(ui_text('一部を読み込めません：{0}（{1}）', 'Some items could not be read: {0} ({1})', folder, type(exc).__name__))
                for directory, dirs, files in os.walk(boundary, followlinks=False, onerror=walk_error):
                    entries += 1 + len(dirs) + len(files)
                    if entries > 5000 or time.monotonic() > deadline:
                        warn(ui_text('検索上限に達しました。検索が途中のため、自動入力は行いません。', 'Search limit reached. Search incomplete; no paths filled automatically.'))
                        return dict(candidates=candidates, searched=searched, warnings=warnings, complete=False)
                    current = Path(directory)
                    dirs[:] = sorted(d for d in dirs if not (current / d).is_symlink()
                                     and (current / d).resolve().is_relative_to(boundary))
                    if kind == 'qwen3' and 'config.json' in files:
                        paths = [current]  # A sharded Qwen model is one candidate, not separate weights.
                        dirs[:] = []
                    else:
                        paths = [current / name for name in sorted(files)
                                 if Path(name).suffix.lower() == '.safetensors']
                    for path in paths:
                        if path.is_symlink() or not path.resolve().is_relative_to(boundary):
                            continue
                        if re.search(r'-\d+-of-\d+\.safetensors$', path.name):
                            warnings.append(ui_text('分割モデル単体は候補から除外しました：{0}', 'Excluded an individual model shard: {0}', path.name))
                            continue
                        try:
                            selected = model_selection(kind, str(path), root)
                        except (OSError, ValueError) as exc:
                            warnings.append(ui_text('候補から除外：{0}（{1}）', 'Excluded candidate: {0} ({1})', path.name, ui_pair(exc)))
                            continue
                        value = str(selected['path'])
                        if value not in candidates[kind]:
                            candidates[kind].append(value)
    return dict(candidates=candidates, searched=searched, warnings=warnings, complete=complete)


def validate_model_files(kind, path):
    """Check safetensors headers only; exact architecture checks belong to sd-scripts."""
    from safetensors import safe_open
    files = qwen_model_files(path) if path.is_dir() else [path]
    keys = set()
    for file in files:
        try:
            with safe_open(file, framework="np") as weights:
                for original_key in weights.keys():
                    key = original_key
                    prefixes = {"dit": ("net.", "model.diffusion_model."), "qwen3": ("model.",)}.get(kind, ())
                    for prefix in prefixes:
                        if key.startswith(prefix):
                            key = key[len(prefix):]
                            break
                    keys.add(key)
                    if key.endswith(".weight") and weights.get_slice(original_key).get_dtype() not in ("F64", "F32", "F16", "BF16"):
                        raise ValueError(ui_text('{0} は非量子化のfp16/bf16/fp32モデルを指定してください。', 'Use a non-quantized fp16/bf16/fp32 model for {0}.', kind))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(ui_text('{0} の .safetensors を読み込めません。ダウンロード完了・ファイル形式を確認してください。', 'Cannot read {0} .safetensors. Check the file format and download completion.', kind)) from exc
    required = {"dit": ("x_embedder.", "blocks.", "final_layer.", "llm_adapter."),
                "qwen3": ("embed_tokens.", "layers.", "norm.")}
    if not keys or any(not any(key.startswith(prefix) for key in keys) for prefix in required.get(kind, ())):
        raise ValueError(ui_text('{0} のモデル構造がAnima用と一致しません。LoRA単体や別形式ではなくベースモデルを指定してください。', 'The {0} model structure is not compatible with Anima. Specify a base model, not a LoRA or another format.', kind))
    if kind == "vae":
        groups = (("encoder.conv_in.", "decoder.conv_in.", "quant_conv.", "post_quant_conv.",
                   "encoder.mid_block.attentions.0.to_qkv."),
                  ("encoder.conv1.", "decoder.conv1.", "conv1.", "conv2.", "encoder.middle.1.to_qkv."))
        matches = [all(any(key.startswith(prefix) for key in keys) for prefix in group) for group in groups]
        if not (matches[0] or (matches[1] and "conv1.bias" in keys)):
            raise ValueError(ui_text('VAEにはQwen-Image VAEのモデルを指定してください。', 'Use a Qwen-Image VAE model.'))


def estimate_steps(image_count, repeats, epochs, batch_size):
    """Estimate single-GPU steps; aspect-ratio buckets can add partial batches."""
    for name, value in ((ui_text('画像枚数', 'Image count'), image_count), ("repeats", repeats), ("epochs", epochs), ("batch_size", batch_size)):
        minimum = 0 if name == ui_text('画像枚数', 'Image count') else 1
        if type(value) is not int or value < minimum:
            raise ValueError(ui_text('{0} は{1}以上の整数で入力してください。', '{0} must be an integer of at least {1}.', name, minimum))
    per_epoch = (image_count * repeats + batch_size - 1) // batch_size
    return {"steps_per_epoch": per_epoch, "total_steps": per_epoch * epochs}


def show_step_estimate(image_count, repeats, epochs, batch_size):
    from IPython.display import HTML, display
    try:
        estimate = estimate_steps(image_count, repeats, epochs, batch_size)
    except ValueError as exc:
        display(HTML("<small>" + ui_html(ui_text('試算：', 'Estimate: ')) + ui_html(str(exc)) + "</small>"))
        return
    if image_count == 0:
        display(HTML('<small>' + ui_html(ui_text('総stepsの試算：画像枚数を入力してください。', 'Enter an image count to estimate total steps.')) + '</small>'))
        return
    display(HTML(
        "<small>" + ui_html(ui_text('総stepsの試算：約 {0} steps（1 epoch：{1} steps／縦横比によって前後します）', 'Estimated total: approx. {0} steps ({1} steps per epoch; varies with aspect ratio)', format(estimate['total_steps'], ','), format(estimate['steps_per_epoch'], ','))) + "</small>"))


def dataset_file(path, dataset):
    """Keep individual image/caption references inside the selected dataset."""
    root = Path(dataset).resolve()
    resolved = Path(path).resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(ui_text('dataset外を参照するファイルがあります：{0}', 'A file points outside dataset: {0}', Path(path).name))
    return resolved


def index_dataset_captions(dataset):
    captions = {}
    for entry in dataset.iterdir():
        if entry.suffix.lower() == '.txt':
            captions.setdefault(entry.stem.casefold(), []).append(entry)
    return captions


def matching_caption(image, captions):
    matches = captions.get(image.stem.casefold(), ())
    if len(matches) > 1:
        raise ValueError(ui_text('同じ画像に対応するTXTが複数あります。TXTの名前を確認してください。', 'Multiple txt files match one image. Check the filenames.'))
    return matches[0] if matches else image.with_suffix('.txt')


def read_dataset_caption(path, dataset):
    path = dataset_file(path, dataset)
    if not path.exists():
        return ""
    if not path.is_file():
        raise ValueError(ui_text('TXTの場所に通常のファイルがありません：{0}', 'The txt path is not a regular file: {0}', path.name))
    with path.open("rb") as handle:
        raw = handle.read(MAX_CAPTION_BYTES + 1)
    if len(raw) > MAX_CAPTION_BYTES:
        raise ValueError(ui_text('TXTが1ファイルの上限1MiBを超えています：{0}。内容を確認してください。', 'txt exceeds the 1 MiB per-file limit: {0}. Check its contents.', path.name))
    try:
        return raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(ui_text('TXTをUTF-8で読み込めません：{0}。文字コードを確認してください。', 'Could not read txt as UTF-8: {0}. Check its encoding.', path.name)) from exc


def scan_project_images(paths):
    """Read-only image inspection using the same Pillow decoding as the tagger."""
    images = sorted(p for p in paths['dataset'].iterdir()
                    if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'))
    stems = Counter(p.stem.casefold() for p in images)
    caption_files = index_dataset_captions(paths['dataset'])
    count, existing_txt, failed = 0, 0, []
    eligible = []
    for path in images:
        try:
            dataset_file(path, paths['dataset'])
            caption_path = dataset_file(matching_caption(path, caption_files), paths['dataset'])
            if stems[path.stem.casefold()] > 1:
                raise ValueError(ui_text('同名で拡張子の異なる画像があります。画像名を変更してください。', 'Images have the same base filename with different extensions. Rename them.'))
            eligible.append((path, caption_path.is_file()))
        except (OSError, ValueError):
            failed.append(path.name)
    for (path, has_caption), result in zip(eligible, probe_image_files([item[0] for item in eligible], decode=True)):
        if result['error']:
            failed.append(path.name)
        else:
            count += 1
            existing_txt += has_caption
    messages = [ui_text('画像を確認しました：{0}枚 / txtの数：{1}件', 'Images checked: {0} / txt files: {1}', count, existing_txt)]
    if not images:
        messages.append(ui_text('datasetに学習画像を入れてください。', 'Place training images in dataset.'))
    if failed:
        messages.append(ui_text('確認できない画像（破損・同名・参照先を確認）：{0}', 'Unreadable images (check corruption, duplicate names and paths): {0}', ', '.join(failed)))
    message = ui_join(messages, '\n')
    return dict(count=count, total=len(images), failed=failed, message=message)


def inspect_dataset(settings, paths):
    settings.validate()
    model_selections(settings, paths.get('storage_root', paths["root"].parent))
    images = sorted(p for p in paths["dataset"].iterdir()
                    if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"))
    if not images:
        raise ValueError(ui_text('画像フォルダー直下に学習画像を入れてから、もう一度確認してください。', 'Place training images directly in the dataset folder, then check again.'))
    caption_files = index_dataset_captions(paths['dataset'])
    stems, captions = set(), {}
    missing = 0
    for path in images:
        dataset_file(path, paths['dataset'])
        if path.stem.casefold() in stems:
            raise ValueError(ui_text('同じ名前で拡張子だけ異なる画像があります。画像名を一意にしてください。', 'Images share a base filename with different extensions. Use unique image names.'))
        stems.add(path.stem.casefold())
    for path, result in zip(images, probe_image_files(images)):
        if result['error']:
            raise ValueError(ui_text('読み込めない画像があります。中身がPNG・JPEG・WEBP・BMPの画像を使用してください。', 'Some images cannot be read. Use PNG, JPEG, WEBP or BMP image contents.'))
        caption_path = matching_caption(path, caption_files)
        caption = read_dataset_caption(caption_path, paths['dataset'])
        if not caption:
            missing += 1
        captions[path.name] = caption
    estimate = estimate_steps(len(images), settings.repeats, settings.epochs, settings.batch_size)
    return {"images": images, "captions": captions, "missing_captions": missing,
            "ignored_npz": sum(p.is_file() and p.suffix.lower() == '.npz'
                               for p in paths['dataset'].iterdir()),
            "resolution": settings.resolution, **estimate}


def training_caption(text, trigger, fallback):
    text = text.strip()
    prefix = split_trigger_words(trigger)
    if not prefix:
        return text or fallback
    tags = [tag.strip() for tag in text.split(",")]
    remaining = [tag for tag in tags if tag and tag not in prefix]
    return ", ".join(prefix + remaining)


def runtime_cache_parent(paths):
    """Do not trust TMPDIR if it points into Drive or the user's dataset."""
    parent = (Path('/content') if Path('/content').is_dir() else Path(tempfile.gettempdir())).resolve()
    parent = (parent / 'anima_training_cache').resolve()
    protected = [paths['dataset'], paths.get('storage_root', paths['root'])]
    if parent.is_relative_to(Path('/content/drive').resolve()) or any(
        parent.is_relative_to(Path(path).resolve()) for path in protected
    ):
        raise ValueError(ui_text('一時キャッシュの保存先がDriveまたはdataset内です。ランタイムの一時領域を確認してください。', 'The temporary cache is inside Drive or dataset. Check the runtime temporary directory.'))
    parent.mkdir(parents=True, exist_ok=True)
    return parent


def probe_image_files(files, *, decode=False, cancel=None):
    """Inspect a batch with the owned decoder, never with the kernel's Pillow."""
    if not files:
        return []
    prepare_image_environment()
    parent = runtime_cache_parent({'dataset': Path(files[0]).parent, 'root': Path(files[0]).parent})
    with tempfile.TemporaryDirectory(prefix='image-check-', dir=parent) as scratch:
        request_path, result_path = Path(scratch) / 'request.json', Path(scratch) / 'result.json'
        request_path.write_text(json.dumps({'paths': [str(path) for path in files], 'decode': decode}), encoding='utf-8')
        runner = CommandRunner(threading.Event() if cancel is None else cancel, lambda text: None,
                               private_paths=(*files, scratch))
        runner.run([str(training_python()), '-I', '-B', '-c', IMAGE_PROBE_SCRIPT,
                    str(request_path), str(result_path), DEPENDENCY_PINS['Pillow']],
                   ui_text('画像の検査', 'Checking images'), timeout=max(120, len(files) * 10))
        limit = 1024 + len(files) * 256
        with result_path.open('rb') as handle:
            raw = handle.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(ui_text('画像検査の結果が大きすぎます。', 'Image inspection results are too large.'))
        results = json.loads(raw)
        valid = (isinstance(results, list) and len(results) == len(files) and all(
            isinstance(item, dict) and set(item) == {'width', 'height', 'error'}
            and type(item['width']) is int and type(item['height']) is int
            and item['width'] >= 0 and item['height'] >= 0
            and isinstance(item['error'], str) and len(item['error']) <= 80
            and (item['error'] or (item['width'] > 0 and item['height'] > 0))
            for item in results))
        if not valid:
            raise ValueError(ui_text('画像検査の結果を読み込めません。', 'Could not read image inspection results.'))
        return results


def stage_dataset(settings, report, destination, cancel=None):
    """Create a training copy; never rewrite captions or remove source caches."""
    destination = Path(destination)
    if any(destination.resolve().is_relative_to(source.parent.resolve()) for source in report['images']):
        raise ValueError(ui_text('学習用コピーを元のdataset内には作成できません。', 'Training copies cannot be created inside the original dataset.'))
    destination.mkdir(parents=True, exist_ok=False)
    copied = []
    for source in report["images"]:
        if cancel is not None and cancel.is_set():
            raise TrainingCancelled()
        # Copies also work on mounted Drive, where symlinks are not supported.
        checked = dataset_file(source, source.parent)
        shutil.copy2(checked, destination / source.name)
        copied.append(destination / source.name)
        caption = training_caption(report["captions"][source.name], settings.trigger_word, settings.project_name)
        (destination / source.with_suffix(".txt").name).write_text(caption, encoding="utf-8")
    if any(item['error'] for item in probe_image_files(copied, cancel=cancel)):
        raise ValueError(ui_text('学習用コピーに読み込めない画像があります。元の画像を確認してください。', 'Some training copies are unreadable. Check the original images.'))
    return destination


GPU_PROBE_SCRIPT = '''import json, torch
from importlib.metadata import version
ok = torch.cuda.is_available()
info = dict(available=ok, bf16=False, name="unavailable", vram_gb=0,
            torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
            bitsandbytes_version=version("bitsandbytes"))
if ok:
    props = torch.cuda.get_device_properties(0)
    info.update(name=props.name, vram_gb=round(props.total_memory / 1024**3, 1),
                capability=[props.major, props.minor])
    # CUDA compute capability 8+ is required; emulation is not native support.
    if props.major >= 8:
        try:
            info["bf16"] = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            info["bf16"] = bool(torch.cuda.is_bf16_supported())
print(json.dumps(info))
'''


def speed_diagnostics(gpu, settings, precision):
    # Explicit allowlist: no user names, paths, prompts, hostnames or device UUIDs.
    return {**{key: gpu.get(key) for key in (
        'name', 'vram_gb', 'capability', 'torch_version', 'cuda_version', 'bf16', 'bitsandbytes_version')},
        'mixed_precision': precision,
        'cache_text_encoder_outputs': not settings.shuffle_tags,
        'shuffle_tags': settings.shuffle_tags,
        'gradient_checkpointing': settings.gradient_checkpointing, 'batch_size': settings.batch_size}


def choose_precision(requested, gpu):
    if requested not in PRECISIONS:
        raise ValueError(ui_text('計算精度の選択値を確認してください。', 'Check the selected precision.'))
    if not gpu.get("available"):
        raise ValueError(ui_text('Colabの「ランタイムのタイプを変更」でGPUを選択してください。', 'Select a GPU in Colab under Change runtime type.'))
    if requested in ("bf16", "full_bf16") and not gpu.get("bf16"):
        raise ValueError(ui_text('このGPUではbf16を使用できません。fp16を選んでください。', 'This GPU does not support bf16. Select fp16.'))
    return requested


def optimizer_arguments(settings):
    if settings.optimizer in ('SGDNesterov', 'SGDNesterov8bit'):
        return [f'momentum={settings.optimizer_momentum}', 'weight_decay=0.1']
    if settings.optimizer == 'Adafactor':
        return ['scale_parameter=False', 'relative_step=False', 'warmup_init=False', 'weight_decay=0.1']
    return ['weight_decay=0.1', 'betas=[0.9,0.99]']


def build_configs(settings, report, paths, models, dataset_dir, precision):
    settings.validate()
    cache_text = not settings.shuffle_tags
    train = {
        "pretrained_model_name_or_path": str(models["dit"]), "qwen3": str(models["qwen3"]),
        "vae": str(models["vae"]), "qwen_image_vae_2d": True,
        "train_batch_size": settings.batch_size, "seed": 42,
        "sdpa": True, "gradient_checkpointing": settings.gradient_checkpointing,
        "mixed_precision": {"fp32": "no", "full_fp16": "fp16", "full_bf16": "bf16"}.get(precision, precision),
        "cache_latents": True, "cache_latents_to_disk": True,
        "cache_text_encoder_outputs": cache_text,
        "cache_text_encoder_outputs_to_disk": cache_text,
        "timestep_sampling": "shift", "discrete_flow_shift": 1.0, "weighting_scheme": "none",
        "network_module": "networks.lora_anima", "network_dim": settings.network_dim,
        "network_alpha": settings.network_alpha,
        "network_train_unet_only": True,
        "learning_rate": settings.unet_lr, "unet_lr": settings.unet_lr,
        "optimizer_type": settings.optimizer, "optimizer_args": optimizer_arguments(settings),
        "lr_scheduler": settings.lr_scheduler, "max_grad_norm": 0.0 if settings.optimizer == 'Adafactor' else 1.0,
        "lr_warmup_steps": 0 if settings.lr_scheduler == "constant" else settings.lr_warmup_percent / 100.0,
        "save_precision": "bf16" if precision in ("bf16", "full_bf16") else "fp16",
        "save_model_as": "safetensors", "save_every_n_epochs": settings.save_every_n_epochs,
        "save_last_n_epochs": settings.keep_only_last_n_epochs, "output_name": settings.project_name,
        "output_dir": str(paths["output"]), "logging_dir": str(paths["logs"]), "log_with": "tensorboard",
        "max_train_epochs": settings.epochs,
    }
    if precision in ('full_fp16', 'full_bf16'):
        train[precision] = True
    if settings.lr_scheduler == "cosine_with_restarts":
        train["lr_scheduler_num_cycles"] = settings.lr_scheduler_num_cycles
    elif settings.lr_scheduler == "polynomial":
        train["lr_scheduler_power"] = settings.lr_scheduler_power
    data = {
        "general": {"caption_extension": ".txt",
                    "shuffle_caption": settings.shuffle_tags,
                    "keep_tokens": settings.activation_tags},
        "datasets": [{"resolution": report["resolution"], "batch_size": settings.batch_size,
                      "enable_bucket": True, "bucket_reso_steps": 64,
                      "min_bucket_reso": 512, "max_bucket_reso": 1536,
                      "subsets": [{"image_dir": str(dataset_dir), "num_repeats": settings.repeats,
                                   "class_tokens": ", ".join(split_trigger_words(settings.trigger_word)) or settings.project_name}]}],
    }
    return train, data


class TrainingCancelled(Exception):
    pass


class CommandFailed(RuntimeError):
    def __init__(self, label, returncode, log):
        super().__init__(ui_text('{0} に失敗しました（終了コード {1}）。▶ 詳細ログ（末尾）を確認してください。', '{0} failed (exit code {1}). Check ▶ Detailed logs (tail).', label, returncode))
        self.error_log = extract_error_log(log)


def extract_error_log(text):
    """Pick traceback/error context, without treating ordinary warnings as a failure."""
    clean = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', redact_log_text(text))
    lines = clean.replace('\r', '\n').splitlines()
    starts = [i for i, line in enumerate(lines) if 'Traceback (most recent call last)' in line]
    if starts:
        selected = lines[starts[-1]:]
        if len(selected) > 80:
            selected = selected[:2] + [ui_text('…中間の呼び出しを省略…', '…intermediate calls omitted…')] + selected[-77:]
    else:
        errors = [i for i, line in enumerate(lines) if re.search(
            r'\b(?:\w+Error|\w+Exception)\s*:|\bERROR\b|CUDA VERSION MISMATCH|'
            r'Configured CUDA binary not found|No space left on device|No matching distribution found', line)]
        selected = []
        for i in sorted({j for i in errors for j in range(max(0, i-2), min(len(lines), i+10))}):
            selected.append(lines[i])
        selected = selected[-80:]
    return '\n'.join(selected)[-12000:]


def redact_log_text(text, private_paths=()):
    """Best-effort masking of log text only; never read credentials or change inputs."""
    text = str(text)
    # Remove credential-bearing URLs, while retaining ordinary public documentation URLs.
    text = re.sub(r'https?://[^\s<>\"\']+',
                  lambda match: ui_text('[URL非表示]', '[URL hidden]') if any(mark in match[0] for mark in ('?', '#', '@')) else match[0], text)
    text = re.sub(r'(?i)\b(?:(?:proxy-)?authorization|(?:set-)?cookie)[\"\']?\s*[:=][^\r\n]*',
                  ui_text('認証ヘッダー: [非表示]', 'Authorization header: [hidden]'), text)
    text = re.sub(r'(?i)\b(Bearer|Basic)\s+[^\s\"\']+', ui_text('\\1 [非表示]', '\\1 [hidden]'), text)
    text = re.sub(r'\b(?:hf_[A-Za-z0-9]{6,}|gh[pousr]_[A-Za-z0-9]{6,}|github_pat_[A-Za-z0-9_]{6,})\b',
                  ui_text('[トークン非表示]', '[token hidden]'), text)
    text = re.sub(r'''(?ix)(["']?(?:access_token|refresh_token|api[_-]?key|hf_token|token|password|secret)["']?\s*[:=]\s*)
                     (?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"']+)''', ui_text('\\1[非表示]', '\\1[hidden]'), text)
    # Drive paths and user home paths may contain spaces: quoted paths stay quoted.
    paths = r'(?:/content/drive/|/home/|/Users/|(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]+\\)'
    text = re.sub(r'(["\'])' + paths + r'[^\r\n]*?\1', lambda m: m[1] + ui_text('[個人パス非表示]', '[private path hidden]') + m[1], text)
    text = re.sub(paths + r'[^\r\n\"\'<>]*', ui_text('[個人パス非表示]', '[private path hidden]'), text)
    for path in sorted({str(p) for p in private_paths if str(p)}, key=len, reverse=True):
        text = text.replace(path, ui_text('[指定パス非表示]', '[selected path hidden]'))
    text = re.sub(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', ui_text('[メール非表示]', '[email hidden]'), text)
    return text


class LogRedactor:
    """Keep unfinished records private, including tokens split across reads."""
    def __init__(self, private_paths=()):
        self.private_paths = private_paths
        self.pending = ''
        self.oversized = False

    def feed(self, text, final=False):
        records = []
        for part in re.split(r'([\r\n])', text):
            if part in ('\r', '\n'):
                records.append((ui_text('[長すぎるログ行を省略]', '[oversized log line omitted]') if self.oversized else
                                redact_log_text(self.pending, self.private_paths)) + part)
                self.pending, self.oversized = '', False
            elif not self.oversized:
                if len(self.pending) + len(part) > 65536:
                    self.pending, self.oversized = '', True
                else:
                    self.pending += part
        if final and (self.pending or self.oversized):
            records.append(ui_text('[長すぎるログ行を省略]', '[oversized log line omitted]') if self.oversized else
                           redact_log_text(self.pending, self.private_paths))
            self.pending, self.oversized = '', False
        return ''.join(records)


class CommandRunner:
    """Run owned subprocesses without a shell, with cancellation and bounded UI logs."""

    def __init__(self, cancel, on_log, on_tick=None, *, private_paths=()):
        self.cancel, self.on_log = cancel, on_log
        self.on_tick = on_tick
        self.private_paths = private_paths

    def run(self, command, label, *, cwd=None, timeout=None, log_path=None):
        if self.cancel.is_set():
            raise TrainingCancelled()
        # A file avoids PIPE deadlocks and lets a silent child be interrupted.
        with tempfile.TemporaryDirectory(prefix="anima-command-") as scratch:
            transcript = Path(scratch) / "stdout.log"
            return self._run(command, label, cwd, timeout, log_path, transcript)

    def _run(self, command, label, cwd, timeout, log_path, transcript):
        with transcript.open("wb") as sink, transcript.open("rb") as reader:
            child_env = None
            if command[0] == str(training_python()):
                child_env = os.environ.copy()
                # Apply only to the owned venv child, never to Colab or stored credentials.
                for name in ('PYTHONPATH', 'PYTHONHOME', 'BNB_CUDA_VERSION'):
                    child_env.pop(name, None)
                child_env['PYTHONNOUSERSITE'] = '1'
            process = subprocess.Popen(command, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT,
                                       env=child_env,
                                       start_new_session=(os.name == "posix"))
            started, offset, tail = time.monotonic(), 0, ""
            error_context = ''
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            redactor = LogRedactor(self.private_paths)
            def publish(text):
                nonlocal tail, error_context
                if text:
                    tail = (tail + text)[-12000:]
                    found = extract_error_log(tail) or extract_error_log(text)
                    if found:
                        error_context = found
                    self.on_log(tail)
                    if log_path is not None:
                        with Path(log_path).open("ab") as log:
                            log.write(text.encode('utf-8'))
            try:
                while True:
                    if self.cancel.is_set():
                        raise TrainingCancelled()
                    if timeout is not None and time.monotonic() - started > timeout:
                        raise TimeoutError(ui_text('{0} がタイムアウトしました。再実行してください。', '{0} timed out. Run again.', label))
                    try:
                        process.wait(timeout=0.3)
                        finished = True
                    except subprocess.TimeoutExpired:
                        finished = False
                    # The read handle never changes the child's file offset.
                    size = os.fstat(sink.fileno()).st_size
                    while size > offset:
                        chunk = reader.read(min(size - offset, 65536))
                        offset += len(chunk)
                        publish(redactor.feed(decoder.decode(chunk)))
                    if finished:
                        publish(redactor.feed(decoder.decode(b'', final=True), final=True))
                    if self.on_tick is not None:
                        self.on_tick()
                    if finished:
                        break
                if process.returncode != 0:
                    raise CommandFailed(label, process.returncode, error_context or tail)
                return tail
            finally:
                if process.poll() is None:
                    if os.name == "posix":
                        import signal
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    else:
                        process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name == "posix":
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            process.kill()
                        process.wait()


def verify_engine(engine_dir=None):
    """Verify the pinned Git objects and working files before executing code."""
    engine_dir = ENGINE_DIR if engine_dir is None else Path(engine_dir)
    root = engine_dir.resolve()
    message = ui_text('学習エンジンの取得元・バージョン・ファイルを確認できません。GPUランタイムを再接続して再実行してください。', 'Could not verify the training engine source, revision or files. Reconnect the GPU runtime and run again.')
    if engine_dir.is_symlink() or not (root / '.git').is_dir() or (root / '.git').is_symlink():
        raise RuntimeError(message)

    def git(*arguments):
        try:
            result = subprocess.run(
                ['git', '--no-replace-objects', '-c', 'core.fsmonitor=false', '-C', str(root), *arguments],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=120)
            return result.stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(message) from exc

    if (git('remote', 'get-url', 'origin').decode().strip().removesuffix('.git') != ENGINE_REPO
            or git('rev-parse', 'HEAD').decode().strip() != ENGINE_REVISION
            or Path(os.fsdecode(git('rev-parse', '--show-toplevel')).strip()).resolve() != root):
        raise RuntimeError(message)
    # Index flags such as assume-unchanged must not hide modified source files.
    git('fsck', '--full', '--strict', '--no-reflogs')
    expected = set()
    for entry in git('ls-tree', '-r', '-z', '--full-tree', ENGINE_REVISION).split(b'\0'):
        if not entry:
            continue
        info, name = entry.split(b'\t', 1)
        mode, kind, object_id = info.split()
        relative = Path(os.fsdecode(name))
        file = root / relative
        if (kind != b'blob' or mode not in (b'100644', b'100755') or relative.is_absolute()
                or '..' in relative.parts or file.is_symlink() or not file.is_file()
                or not file.resolve().is_relative_to(root)):
            raise RuntimeError(message)
        digest = hashlib.sha1(f'blob {file.stat().st_size}\0'.encode())
        with file.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest().encode() != object_id:
            raise RuntimeError(message)
        expected.add(relative.as_posix())
    if 'anima_train_network.py' not in expected or 'requirements.txt' not in expected:
        raise RuntimeError(message)
    for directory, dirs, files in os.walk(root, followlinks=False):
        current = Path(directory)
        if current == root:
            dirs[:] = [name for name in dirs if name != '.git']
        if any((current / name).is_symlink() for name in dirs + files):
            raise RuntimeError(message)
        for name in files:
            relative = (current / name).relative_to(root)
            # pip metadata is data, and Python uses a separate per-run bytecode directory.
            generated = ((relative.parent.name == '__pycache__' and relative.suffix == '.pyc')
                         or (relative.parts[0] == 'library.egg-info' and relative.suffix in ('.txt', '')))
            if relative.as_posix() not in expected and not generated:
                raise RuntimeError(message)


def training_python():
    return TRAINING_ENV_DIR / 'bin' / 'python'


def prepare_image_environment():
    """Prepare Pillow only in the owned venv; do not replace kernel packages."""
    global IMAGE_ENVIRONMENT_READY
    key = (str(training_python()), DEPENDENCY_PINS['Pillow'])
    if IMAGE_ENVIRONMENT_READY == key and training_python().is_file():
        return
    print(ui_text('専用の画像処理環境を準備しています…', 'Preparing isolated image processing…'))
    runner = CommandRunner(threading.Event(), lambda text: None)
    try:
        prepare_training_venv(runner)
        runner.run([str(training_python()), '-I', '-m', 'pip', '--isolated', 'install', '-q', '--no-deps',
                    '--only-binary=:all:', '--index-url', 'https://pypi.org/simple',
                    'Pillow==' + DEPENDENCY_PINS['Pillow']], ui_text('Pillowの準備', 'Preparing Pillow'), timeout=600)
        version = runner.run([str(training_python()), '-I', '-B', '-c', IMAGE_VERSION_SCRIPT],
                             ui_text('画像処理環境の確認', 'Checking image processing'), timeout=60)
        if version.strip() != DEPENDENCY_PINS['Pillow']:
            raise RuntimeError(ui_text('専用環境のPillowが固定版と一致しません。', 'Pillow in the isolated environment does not match the pinned version.'))
    except (OSError, RuntimeError, TimeoutError) as exc:
        detail = getattr(exc, 'error_log', '') or redact_log_text(exc)
        raise RuntimeError(ui_text('画像処理環境を準備できませんでした。①を再実行してください。', 'Could not prepare image processing. Run ① again.') + '\n' + detail) from None
    IMAGE_ENVIRONMENT_READY = key


def prepare_training_venv(runner):
    """Isolate training dependencies without inheriting Colab's site-packages."""
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError(ui_text('固定した学習環境の対象はPython 3.11〜3.13です。現在のColabに対応する配布版を確認してください。', 'The pinned training environment supports Python 3.11–3.13. Check for a release compatible with the current Colab runtime.'))
    if TRAINING_ENV_DIR.is_symlink() or (TRAINING_ENV_DIR.exists() and not TRAINING_ENV_DIR.is_dir()):
        raise ValueError(ui_text('学習専用環境の保存先が通常のフォルダーではありません。ランタイムを接続し直してください。', 'The training environment path is not a regular folder. Reconnect the runtime.'))
    config = TRAINING_ENV_DIR / 'pyvenv.cfg'
    if config.is_symlink():
        raise ValueError(ui_text('学習専用環境の設定ファイルがリンクになっています。ランタイムを接続し直してください。', 'The training environment config is a link. Reconnect the runtime.'))
    if config.is_file() and not re.search(r'(?m)^include-system-site-packages\s*=\s*false\s*$', config.read_text(encoding='utf-8'), re.I):
        raise ValueError(ui_text('学習専用環境がColabのライブラリを共有しています。ランタイムを接続し直してください。', 'The training environment shares Colab libraries. Reconnect the runtime.'))
    if not training_python().is_file() or not config.is_file():
        runner.run([sys.executable, '-m', 'venv', '--without-pip', str(TRAINING_ENV_DIR)],
                   ui_text('学習専用環境の作成', 'Creating the training environment'), timeout=180)
    # Colab's Python may lack a working ensurepip. Host pip can seed an
    # explicitly targeted venv without installing into the notebook kernel.
    # Also repairs the pip-less environment left by a previous failed creation.
    runner.run([sys.executable, '-m', 'pip', '--python', str(training_python()),
                'install', '-q', '--only-binary=:all:', '--no-deps',
                '--index-url', 'https://pypi.org/simple', 'pip==' + DEPENDENCY_PINS['pip']],
               ui_text('学習専用環境のpipを準備', 'Preparing pip for the training environment'), timeout=600)


def ensure_environment(runner):
    global ENVIRONMENT_READY
    environment_key = (ENGINE_REVISION, tuple(DEPENDENCY_PINS.items()))
    if not ENGINE_DIR.exists() and not ENGINE_DIR.is_symlink():
        ENGINE_DIR.parent.mkdir(parents=True, exist_ok=True)
        # An interrupted download never becomes the reusable engine directory.
        with tempfile.TemporaryDirectory(prefix="anima-engine-", dir=ENGINE_DIR.parent) as scratch:
            staged = Path(scratch) / "source"
            runner.run(["git", "clone", "--no-checkout", "--depth", "1", ENGINE_REPO, str(staged)],
                       ui_text('学習エンジンの取得', 'Fetching the training engine'), timeout=600)
            runner.run(["git", "-C", str(staged), "fetch", "--depth", "1", "origin", ENGINE_REVISION],
                       ui_text('固定バージョンの取得', 'Fetching the pinned revision'), timeout=600)
            runner.run(["git", "-c", "core.autocrlf=false", "-c", f"core.hooksPath={os.devnull}",
                        "-C", str(staged), "checkout", "--detach", ENGINE_REVISION],
                       ui_text('固定バージョンの準備', 'Preparing the pinned revision'), timeout=120)
            verify_engine(staged)
            if runner.cancel.is_set():
                raise TrainingCancelled()
            if ENGINE_DIR.exists() or ENGINE_DIR.is_symlink():
                raise FileExistsError(ui_text('学習エンジンの保存先が取得中に作成されました。再実行してください。', 'The engine destination was created during download. Run again.'))
            staged.rename(ENGINE_DIR)
    verify_engine()
    if ENVIRONMENT_READY == environment_key and training_python().is_file():
        return
    prepare_training_venv(runner)
    runner.run([str(training_python()), '-m', 'pip', 'install', '-q',
                'torch==' + DEPENDENCY_PINS['torch'], 'torchvision==' + DEPENDENCY_PINS['torchvision'],
                '--index-url', TORCH_INDEX], ui_text('PyTorch・CUDA 12.6版の準備', 'Preparing PyTorch with CUDA 12.6'), timeout=1800)
    with tempfile.TemporaryDirectory(prefix="anima-install-") as scratch:
        runner.run([str(training_python()), "-B", "-X", f"pycache_prefix={scratch}",
                    "-m", "pip", "install", "-q", "-r", "requirements.txt",
                    *[f"{name}=={version}" for name, version in DEPENDENCY_PINS.items()]],
                   ui_text('依存関係のインストール', 'Installing dependencies'), cwd=ENGINE_DIR, timeout=1800)
    runner.run([str(training_python()), '-m', 'pip', 'check'],
               ui_text('依存関係の確認', 'Checking dependencies'), timeout=60)
    ENVIRONMENT_READY = environment_key


def model_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_model_download_environment(runner):
    """Use the training venv for Hub downloads, without installing the GPU stack."""
    global MODEL_DOWNLOAD_READY
    key = (str(training_python()), DEPENDENCY_PINS['pip'], DEPENDENCY_PINS['huggingface_hub'])
    if MODEL_DOWNLOAD_READY != key or not training_python().is_file():
        prepare_training_venv(runner)
        runner.run([str(training_python()), '-m', 'pip', 'install', '-q',
                    '--index-url', 'https://pypi.org/simple',
                    'huggingface_hub==' + DEPENDENCY_PINS['huggingface_hub']],
                   ui_text('モデル取得用ライブラリの準備', 'Preparing model download dependencies'), timeout=600)
        MODEL_DOWNLOAD_READY = key
    runner.python = str(training_python())


def download_temporary_model(kind, runner):
    """Keep official model weights on the runtime's local filesystem."""
    root = TEMP_MODEL_ROOT
    if root.is_symlink() or os.path.ismount(root) or root.resolve() != root.absolute():
        raise ValueError(ui_text('一時モデルの保存先が別の場所を参照しています。Colab内の一時領域を確認してください。', 'The temporary model folder points elsewhere. Check the local Colab runtime folder.'))
    return download_official_model(kind, root, runner, staging_parent=root)


def download_official_model(kind, storage_root, runner, *, staging_parent=None):
    """Prepare a verified official model and return its path for the UI."""
    if kind not in ASSET_FILES:
        raise ValueError(ui_text('取得するモデルの指定を確認してください。', 'Check the model download selection.'))
    root = absolute_storage_path(storage_root)
    selection = model_selection(kind, '', root)
    if staging_parent is not None:
        staging_parent.mkdir(parents=True, exist_ok=True)
    existed = selection['path'].exists()
    if not existed:
        prepare_model_download_environment(runner)
    path = fetch_model(kind, selection, runner, staging_parent=staging_parent)
    state = ui_text('保存済みの公式モデルを確認', 'Saved official model verified') if existed else ui_text('ダウンロード完了', 'Download complete')
    return dict(path=str(path), message=f'{MODEL_FOLDERS[kind]}：{state}')


def fetch_model(kind, selection, runner, *, staging_parent=None):
    path = selection["path"]
    if not selection["download"]:
        return path
    relative = ASSET_FILES[kind]
    label = "Checkpoint" if kind == "dit" else kind
    expected_digest = OFFICIAL_MODEL_SHA256[kind]
    if path.is_symlink():
        raise ValueError(ui_text('{0} の公式モデル保存先にリンクがあります。「2. モデル」で実ファイルのパスを指定してください。', 'The official {0} path is a link. Specify a regular model file in the model settings.', label))
    # Only the complete pinned asset is reusable, regardless of its filename.
    if path.exists():
        try:
            matches = (path.is_file() and path.stat().st_size > 0
                       and model_digest(path) == expected_digest)
        except (OSError, ValueError):
            matches = False
        if not matches:
            raise ValueError(ui_text('{0} の公式モデル保存先に、固定ハッシュと一致しないファイルがあります。既存ファイルは変更しません。持ち込みモデルなら「2. モデル」でそのパスを指定してください。', 'A file at the official {0} path does not match the pinned hash. The existing file is unchanged. For your own model, enter its path in the model settings.', label))
        # The pinned digest verifies the complete official asset, including its
        # header. Architecture checks also run before training all chosen models.
        return path
    cache_setup = (
        "os.environ['HF_HOME']=os.path.join(sys.argv[2],'.huggingface'); "
        "os.environ['HF_HUB_CACHE']=os.path.join(sys.argv[2],'.huggingface','hub'); "
        "os.environ['HF_XET_CACHE']=os.path.join(sys.argv[2],'.huggingface','xet'); "
    ) if staging_parent is not None else ""
    script = "import os,sys; " + cache_setup + (
        "os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='60'; "
        "os.environ['HF_HUB_ETAG_TIMEOUT']='60'; "
        "from huggingface_hub import hf_hub_download; "
        "hf_hub_download(repo_id='circlestone-labs/Anima',filename=sys.argv[1],local_dir=sys.argv[2],"
        f"revision='{OFFICIAL_MODEL_REVISION}',token=False,endpoint='https://huggingface.co')"
    )
    # The repository's split_files hierarchy exists only in this temporary area.
    with tempfile.TemporaryDirectory(prefix="anima-model-", dir=staging_parent) as scratch:
        runner.run([getattr(runner, 'python', sys.executable), "-c", script, relative, scratch], ui_text('{0} の取得', 'Downloading {0}', label), timeout=7200)
        downloaded = Path(scratch) / relative
        if not downloaded.is_file() or downloaded.stat().st_size == 0:
            raise RuntimeError(ui_text('{0} のダウンロードが完了していません。再実行してください。', '{0} download is incomplete. Run again.', label))
        path.parent.mkdir(parents=True, exist_ok=True)
        target = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', suffix='.part', delete=False)
        staged = Path(target.name)
        try:
            with target, downloaded.open('rb') as source:
                shutil.copyfileobj(source, target, 8 * 1024 * 1024)
            if model_digest(staged) != expected_digest:
                raise ValueError(ui_text('{0} が公式モデルのハッシュと一致しません。保存せずに停止しました。再取得してください。', '{0} does not match the official hash. Stopped without saving; download again.', label))
            # Both names are on the destination filesystem. Publish without overwriting a concurrent download.
            if os.name == 'nt':
                staged.rename(path)
            else:
                move = subprocess.run(['mv', '-nT', '--', str(staged), str(path)], capture_output=True)
                if staged.exists() and os.path.lexists(path):
                    raise FileExistsError(path.name)
                move.check_returncode()
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or model_digest(path) != expected_digest:
                raise
        finally:
            staged.unlink(missing_ok=True)
    return path


def validate_output_names(settings, output_dir):
    """Allow same-name LoRA overwrites, but reject links and non-file targets."""
    settings.validate()
    output_dir = Path(output_dir)
    epochs = set(range(settings.save_every_n_epochs, settings.epochs, settings.save_every_n_epochs))
    removed = {epoch - settings.save_every_n_epochs * settings.keep_only_last_n_epochs for epoch in epochs}
    epochs.update(epoch for epoch in removed if epoch >= 0)
    epochs.add(settings.epochs)
    names = [f'{settings.project_name}.safetensors'] + [
        f'{settings.project_name}-{epoch:06d}.safetensors' for epoch in sorted(epochs)]
    invalid = [name for name in names if (output_dir / name).is_symlink()
               or ((output_dir / name).exists() and not (output_dir / name).is_file())]
    if invalid:
        listed = '、'.join(invalid[:6]) + (ui_text(' ほか{0}件', 'and {0} more', len(invalid) - 6) if len(invalid) > 6 else '')
        raise ValueError(ui_text('LoRAの保存先にリンクまたは通常のファイル以外があります：', 'The LoRA output contains links or non-regular files:') + listed
                         + ui_text('。保存先を確認してください。既存の同名LoRAファイルは上書きできます。', 'Check the output folder. Existing regular LoRA files with the same name may be overwritten.'))


def number_final_lora(settings, output_dir, results):
    """Give only this successful run's unnumbered final save its epoch number."""
    final = output_dir / f'{settings.project_name}.safetensors'
    if final not in results:
        return sorted(results)
    numbered = output_dir / f'{settings.project_name}-{settings.epochs:06d}.safetensors'
    if final.is_symlink() or not final.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError(ui_text('最終LoRAの参照先を確認してください。ファイル名は変更していません。', 'Check the final LoRA path. The filename has not been changed.'))
    if numbered.is_symlink() or (numbered.exists() and not numbered.is_file()):
        raise ValueError(ui_text('連番付きLoRAの保存先にリンクまたはフォルダーがあります。最終LoRAは元の名前で保持しました。', 'The numbered LoRA destination is a link or folder. The final LoRA was kept under its original name.'))
    # Finish the copy before replacing an existing final LoRA, including on Drive.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix='.anima-lora-', suffix='.tmp', delete=False) as target:
            temporary = Path(target.name)
            with final.open('rb') as source:
                shutil.copyfileobj(source, target, 8 * 1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, numbered)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    # Keep the original until the complete numbered file has been written.
    final.unlink()
    return sorted({numbered if path == final else path for path in results})


def train(settings, paths, cancel, on_status, on_log, on_tick=None, on_details=None):
    validate_output_names(settings, paths['output'])
    runner = CommandRunner(cancel, on_log, on_tick, private_paths=(
        *paths.values(), settings.dit_path, settings.qwen3_path, settings.vae_path))
    on_status(ui_text('データを再確認しています', 'Rechecking the dataset'))
    report = inspect_dataset(settings, paths)
    on_status(ui_text('学習環境を準備しています', 'Preparing the training environment'))
    ensure_environment(runner)
    runner.python = str(training_python())
    gpu = json.loads(runner.run([runner.python, "-c", GPU_PROBE_SCRIPT], ui_text('GPUの確認', 'Checking the GPU'), timeout=60).strip().splitlines()[-1])
    precision = choose_precision(settings.precision, gpu)
    if gpu.get('torch_version') != DEPENDENCY_PINS['torch'] or gpu.get('cuda_version') != '12.6':
        raise RuntimeError(ui_text('学習専用環境が固定版PyTorch／CUDA 12.6と一致しません。ランタイムを削除し、⓪から実行してください。', 'The training environment does not match the pinned PyTorch / CUDA 12.6. Delete the runtime and start again from ⓪.'))
    diagnostics = speed_diagnostics(gpu, settings, precision)
    from IPython.display import HTML, display
    cache_label = ui_text('有効', 'Enabled') if diagnostics['cache_text_encoder_outputs'] else ui_text('無効', 'Disabled')
    checkpoint_label = ui_text('有効（省メモリ・再計算あり）', 'Enabled (saves memory; recomputes activations)') if settings.gradient_checkpointing else ui_text('無効（VRAM使用量が増えます）', 'Disabled (uses more VRAM)')
    environment_html = '<pre>' + ui_html(
        ui_text('GPU: {0} / VRAM: {1} GB\n計算精度: {2} / TE出力キャッシュ: {3}\n学習専用環境: PyTorch {4} / CUDA {5} / bitsandbytes {6}\n勾配チェックポイント: {7}', 'GPU: {8} / VRAM: {9} GB\nPrecision: {2} / TE output cache: {3}\nTraining environment: PyTorch {4} / CUDA {5} / bitsandbytes {10}\nGradient checkpointing: {7}', gpu.get('name', '不明'), gpu.get('vram_gb', '不明'), precision, ui_pair(cache_label), gpu['torch_version'], gpu['cuda_version'], gpu.get('bitsandbytes_version', '不明'), ui_pair(checkpoint_label), gpu.get('name', 'Unknown'), gpu.get('vram_gb', 'Unknown'), gpu.get('bitsandbytes_version', 'Unknown'))
    ) + '</pre>'
    if on_details is not None:
        on_details(ui_text('実行環境', 'Runtime'), environment_html)
    else:
        display(HTML(training_details_html(ui_text('実行環境', 'Runtime'), environment_html)))
    on_status(ui_text('モデルを準備しています', 'Preparing models'))
    selections = model_selections(settings, paths.get('storage_root', paths["root"].parent))
    models = {}
    for kind, selection in selections.items():
        label = "Checkpoint" if kind == "dit" else kind
        on_status(ui_text('{0}を準備しています', 'Preparing {0}', label))
        models[kind] = fetch_model(kind, selection, runner)
        validate_model_files(kind, models[kind])
    resolved_models = {kind: {"path": models[kind], "source": selections[kind]["source"]} for kind in models}
    if on_details is not None:
        on_details(ui_text('今回の学習に使用するモデル', 'Models used for this training run'), model_table_html(resolved_models))
    else:
        show_model_table(resolved_models, resolved=True)
    if cancel.is_set():
        raise TrainingCancelled()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    run_dir = paths["logs"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'performance.json').write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')
    model_record = {kind: {"path": str(models[kind]), "source": selections[kind]["source"]} for kind in models}
    (run_dir / "models.json").write_text(json.dumps(model_record, ensure_ascii=False, indent=2), encoding="utf-8")
    # sd-scripts writes caches beside its input images. Only give it a runtime
    # copy, outside Drive; remove this owned directory on success, error or stop.
    with tempfile.TemporaryDirectory(prefix="run-", dir=runtime_cache_parent(paths)) as scratch:
        on_status(ui_text('専用キャッシュ領域に画像・txtをコピーしています。元datasetには書き込みません', 'Copying images and txt to the dedicated cache. The original dataset is not modified.'))
        data_dir = stage_dataset(settings, report, Path(scratch) / "cache", cancel)
        configs = build_configs(settings, report, paths, models, data_dir, precision)
        import toml
        config_paths = [run_dir / "training.toml", run_dir / "dataset.toml"]
        for target, config in zip(config_paths, configs):
            with target.open("w", encoding="utf-8") as handle:
                toml.dump(config, handle)
        (run_dir / "settings.json").write_text(json.dumps(asdict(settings), ensure_ascii=False, indent=2), encoding="utf-8")
        validate_output_names(settings, paths['output'])
        before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in paths["output"].glob("*.safetensors")}
        on_status(ui_text('学習中', 'Training'))
        runner.run([runner.python, "-u", "-B", "-X", f"pycache_prefix={Path(scratch) / 'pycache'}",
                    str(ENGINE_DIR / "anima_train_network.py"),
                    "--config_file", str(config_paths[0]), "--dataset_config", str(config_paths[1])],
                   ui_text('学習', 'Training'), cwd=ENGINE_DIR, log_path=run_dir / "training.log")
        if cancel.is_set():
            raise TrainingCancelled()
        results = [p for p in paths["output"].glob("*.safetensors")
                   if p.stat().st_size > 0 and before.get(p) != (p.stat().st_mtime_ns, p.stat().st_size)]
        if not results:
            raise RuntimeError(ui_text('処理は終了しましたが、新しいLoRAファイルを確認できません。実行ログを確認してください。', 'The process ended but no new LoRA file was found. Check the logs.'))
        on_status(ui_text('最終LoRAのファイル名をエポック番号に統一しています', 'Numbering the final LoRA filename by epoch'))
        results = number_final_lora(settings, paths['output'], results)
        on_log(ui_text('保存ファイル：', 'Saved files:') + ', '.join(path.name for path in results))
        return results


class ColabSession:
    """Settings shared by native Colab form cells; no custom widget runtime."""

    PROJECT_FIELDS = {"trigger_word"}
    MODEL_FIELDS = {"dit_path", "qwen3_path", "vae_path"}
    DATA_FIELDS = {"resolution", "shuffle_tags", "activation_tags", "repeats", "epochs",
                   "batch_size", "save_every_n_epochs", "keep_only_last_n_epochs"}
    TRAINING_FIELDS = {"resolution", "shuffle_tags", "activation_tags", "repeats", "epochs",
                       "batch_size", "save_every_n_epochs", "keep_only_last_n_epochs", "network_dim",
                       "network_alpha", "unet_lr", "lr_scheduler", "gradient_checkpointing",
                       "lr_warmup_percent", "lr_scheduler_num_cycles", "lr_scheduler_power", "precision", "optimizer", "optimizer_momentum"}

    def __init__(self, project_name, storage_root=None, **project_values):
        if set(project_values) - self.PROJECT_FIELDS:
            raise ValueError(ui_text('プロジェクト設定に未対応の項目が含まれています。', 'Project settings contain unsupported fields.'))
        self.base = Settings(project_name=project_name.strip(), **project_values)
        self.base.validate()
        self.storage_root = absolute_storage_path(STORAGE_ROOT if storage_root is None else storage_root)
        self.models_applied = False
        self.data_settings_applied = False
        self.training_applied = False
        self.running = False

    def settings(self):
        return self.base

    def apply_models(self, **values):
        self.models_applied = False
        if set(values) - self.MODEL_FIELDS:
            raise ValueError(ui_text('モデル設定に未対応の項目が含まれています。', 'Model settings contain unsupported fields.'))
        base = Settings(**(asdict(self.base) | values))
        model_selections(base, self.storage_root)
        self.base = base
        self.models_applied = True
        return self.settings()

    def apply_data_settings(self, **values):
        self.data_settings_applied = False
        self.training_applied = False
        if set(values) - self.DATA_FIELDS:
            raise ValueError(ui_text('画像・学習回数の設定に未対応の項目が含まれています。', 'Dataset settings contain unsupported fields.'))
        self.apply_training(**values)
        self.data_settings_applied = True
        # Reconfirm the LoRA cell after changing image or training-count settings.
        self.training_applied = False
        return self.settings()

    def apply_training(self, **values):
        self.training_applied = False
        if set(values) - self.TRAINING_FIELDS:
            raise ValueError(ui_text('学習設定に未対応の項目が含まれています。', 'Training settings contain unsupported fields.'))
        if isinstance(values.get("unet_lr"), str):
            try:
                values["unet_lr"] = float(values["unet_lr"].strip())
            except ValueError as exc:
                raise ValueError(ui_text('{0} は 3e-4 のような数値で入力してください。', 'Enter {0} as a number, e.g. 3e-4.', 'unet_lr')) from exc
        base = Settings(**(asdict(self.base) | values))
        base.validate()
        self.base = base
        self.training_applied = True
        return self.settings()

    def check(self):
        if not self.models_applied:
            raise ValueError(ui_text('①の「2. モデル」を確認し、「設定を反映」を押してください。', 'Check the model settings and apply them.'))
        if not self.training_applied:
            raise ValueError(ui_text('①の学習設定を確認し、「設定を反映」を押してください。', 'Check the training settings and apply them.'))
        settings = self.settings()
        paths = project_paths(settings, self.storage_root)
        validate_output_names(settings, paths['output'])
        return settings, paths, inspect_dataset(settings, paths)

    def start(self):
        if self.running:
            raise RuntimeError(ui_text('学習はすでに実行中です。', 'Training is already running.'))
        output = None
        self.running = True
        try:
            settings, paths, report = self.check()
            output = ColabOutput(summary_html(self, report))
            results = train(settings, paths, threading.Event(), output.status, output.log,
                            on_tick=output.tick, on_details=output.details)
            output.status(ui_text('学習完了：LoRA {0}件を保存しました。', 'Training complete: saved {0} LoRA files.', len(results)), state="complete")
            return results
        except (KeyboardInterrupt, TrainingCancelled):
            if output is None:
                output = ColabOutput()
            output.status(ui_text('学習を停止しました。保存済みのLoRAと元の画像は残っています。', 'Training stopped. Saved LoRA files and original images are preserved.'), state="stopped")
            return []
        except Exception as exc:
            if output is None:
                output = ColabOutput()
            private_paths = (self.storage_root, self.base.dit_path,
                             self.base.qwen3_path, self.base.vae_path)
            failure = redact_log_text(f'{type(exc).__name__}: {exc}', private_paths)
            cause = getattr(exc, 'error_log', '')
            output.log(output.tail + '\n' + (redact_log_text(cause, private_paths) + '\n' if cause else '') + failure)
            output.status(ui_text('学習は完了していません。▶ 詳細ログ（末尾）を確認してください。', 'Training did not complete. Check ▶ Detailed logs (tail).'), state="error")
            raise
        finally:
            self.running = False


def current_session(namespace):
    if not namespace.get("drive_ready", False):
        raise ValueError(ui_text('先に「⓪ Drive接続」の▶を押してください。', 'Run ⓪ Connect Drive first.'))
    session = namespace.get("anima_session")
    if session is None:
        raise ValueError(ui_text('先に①の左にある▶を押して、プロジェクトを準備してください。', 'Run cell ① to prepare the project first.'))
    return session


def start_notebook_training(namespace):
    """Keep raw exceptions and their chains out of notebook output."""
    session = None
    try:
        session = current_session(namespace)
        return session.start()
    except Exception as exc:
        private_paths = (() if session is None else
                         (session.storage_root, session.base.dit_path,
                          session.base.qwen3_path, session.base.vae_path))
        print(redact_log_text(ui_text('学習を開始・完了できませんでした。{0}: {1}', 'Could not start or finish training. {0}: {1}', type(exc).__name__, ui_pair(exc)), private_paths))
        return []


def drive_link_html():
    return '<p><a href="https://drive.google.com/drive/my-drive" target="_blank" rel="noopener">' + ui_html(ui_text('Google Driveを開く', 'Open Google Drive')) + '</a></p>'


def show_paths(paths, completed=False):
    from IPython.display import HTML, display
    def drive_path(path):
        return str(path).replace("/content/drive/MyDrive/", ui_text('マイドライブ / ', 'My Drive / '))
    rows = [(ui_text('LoRAの保存先', 'LoRA output'), drive_path(paths["output"]))]
    if not completed:
        rows.insert(0, (ui_text('画像・キャプションを入れる場所', 'Images and captions folder'), drive_path(paths["dataset"])))
    content = ("<table>" + "".join(
        f"<tr><th style='text-align:left;padding:6px'>{ui_html(label)}</th>"
        f"<td style='padding:6px;overflow-wrap:anywhere'><code>{escape(value)}</code></td></tr>"
        for label, value in rows) + '</table>' + drive_link_html())
    display(HTML(training_details_html(ui_text('保存先', 'Output folder'), content) if completed else content))
    if not completed:
        print(ui_text('画像と同名のキャプションを dataset 直下に入れたら、②へ進んでください。例：001.png と 001.txt', 'Place images and matching captions directly in dataset, then continue to ②, e.g. 001.png and 001.txt.'))


def model_table_html(selections):
    labels = {"dit": "Checkpoint", "qwen3": "CLIP", "vae": "VAE"}
    rows = "".join(
        f"<tr><th style='text-align:left;padding:6px'>{labels[kind]}</th>"
        f"<td style='padding:6px;overflow-wrap:anywhere'><code>{escape(str(selection['path']))}</code>"
        f"<br>{ui_html(selection['source'])}</td></tr>" for kind, selection in selections.items())
    return f"<table>{rows}</table>"


def show_model_table(selections, resolved=False):
    from IPython.display import HTML, display
    title = ui_text('今回の学習に使用するモデル', 'Models used for this training run') if resolved else ui_text('使用予定のモデル（不足分は学習開始時に取得）', 'Selected models (missing models are downloaded at training start)')
    content = model_table_html(selections)
    display(HTML(training_details_html(ui_text('使用モデル', 'Models'), content) if resolved
                 else f"<b>{title}</b>{content}"))


def show_models(session):
    show_model_table(model_selections(session.settings(), session.storage_root))


def scientific_rate(value):
    significand, exponent = format(value, ".12e").split("e")
    return f"{significand.rstrip('0').rstrip('.')}e{int(exponent)}"


def summary_html(session, report):
    settings = session.settings()
    dit_rate = scientific_rate(settings.unet_lr)
    selections = model_selections(settings, session.storage_root)
    models = ui_join([ui_join([f"{MODEL_FOLDERS[kind]}: ", value['source']]) for kind, value in selections.items()], ' / ')
    output_path = str(project_paths(settings, session.storage_root)['output'])
    output_display = ui_join([ui_text('マイドライブ / ', 'My Drive / '), output_path[len('/content/drive/MyDrive/'):]]) if output_path.startswith('/content/drive/MyDrive/') else output_path
    scheduler_parts = [settings.lr_scheduler]
    if settings.lr_scheduler != 'constant':
        scheduler_parts.append(ui_text('ウォームアップ {0}%', 'warmup {0}%', format(settings.lr_warmup_percent, 'g')))
    if settings.lr_scheduler == 'cosine_with_restarts':
        scheduler_parts.append(ui_text('{0}サイクル', '{0} cycles', settings.lr_scheduler_num_cycles))
    elif settings.lr_scheduler == 'polynomial':
        scheduler_parts.append(ui_text('減衰指数 {0}', 'power {0}', format(settings.lr_scheduler_power, 'g')))
    rows = [
        (ui_text('学習画像', 'Training images'), ui_text('{0}枚 / {1}px', '{0} images / {1}px', len(report['images']), report['resolution'])),
        (ui_text('学習量', 'Training length'), ui_text('{0}エポック × 繰り返し{1}回 / 約{2}ステップ', '{0} epochs × {1} repeats / approx. {2} steps', settings.epochs, settings.repeats, format(report['total_steps'], ','))),
        (ui_text('学習率', 'Learning rate'), f'DiT {dit_rate}'),
        (ui_text('学習率の変化', 'LR scheduler'), ui_join(scheduler_parts, ' / ')),
        (ui_text('最適化手法', 'Optimizer'), settings.optimizer + (f' / momentum {settings.optimizer_momentum:g}' if settings.optimizer in ('SGDNesterov', 'SGDNesterov8bit') else '')),
        (ui_text('計算精度の指定', 'Requested precision'), settings.precision),
        (ui_text('LoRAの容量', 'LoRA size'), f"rank {settings.network_dim} / alpha {settings.network_alpha}"),
        (ui_text('勾配チェックポイント', 'Gradient checkpointing'), ui_text('有効', 'Enabled') if settings.gradient_checkpointing else ui_text('無効', 'Disabled')),
        (ui_text('npzの生成先', 'NPZ cache folder'), ui_text('専用のランタイム領域 anima_training_cache/run-…/cache。元datasetには生成しません。終了時に一時コピーごと削除します', 'Dedicated runtime folder: anima_training_cache/run-…/cache. Never generated in the original dataset; removed with temporary copies at the end.')),
        (ui_text('TE出力キャッシュ', 'TE output cache'), ui_text('有効', 'Enabled') if not settings.shuffle_tags
         else ui_text('無効', 'Disabled')),
        (ui_text('バッチサイズ・保存', 'Batch size & saving'), ui_text('{0} / {1}エポックごと・途中LoRAを直近{2}個保持', 'batch {0}; save every {1} epochs; keep last {2} checkpoints', settings.batch_size, settings.save_every_n_epochs, settings.keep_only_last_n_epochs)),
        (ui_text('モデル', 'Models'), models),
        (ui_text('保存先', 'Output folder'), output_display),
    ]
    content = "<table>" + "".join(
        f"<tr><th style='text-align:left;padding:4px 12px 4px 0'>{ui_html(label)}</th>"
        f"<td>{ui_html(value)}</td></tr>" for label, value in rows) + "</table>"
    if report["missing_captions"]:
        content += "<p>" + ui_html(ui_text('キャプションなし：{0}枚。トリガーワード、未入力ならLoRA名を使います。', 'Missing captions: {0} images. Uses trigger words, or the LoRA name if left blank.', report['missing_captions'])) + "</p>"
    return content + drive_link_html()


def show_summary(session, report):
    from IPython.display import HTML, display
    display(HTML(training_details_html(ui_text('学習の詳細', 'Training details'), summary_html(session, report))))


def training_details_html(title, content):
    selectors = ','.join(f'.anima-details[data-ui-language={language}] [lang]:not([lang={language}])' for language in UI_LANGUAGES)
    return (f"<style>{selectors}{{display:none}}</style>"
            f"<details class='anima-details' data-ui-language='{ui_get_language()}' "
            "style='font-size:16px;line-height:1.5;margin:12px 0'>"
            f"<summary>{ui_html(title)}</summary>{content}</details>")


def training_progress_html(text):
    return ("<div style='font-size:16px;line-height:1.5;white-space:pre-wrap;"
            "overflow-wrap:anywhere;margin:12px 0'>" + escape(text) + "</div>")


def parse_training_progress(text):
    """Read only sd-scripts' training bar, never download/cache progress bars."""
    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    matches = list(re.finditer(
        r"(?:^|[\r\n])\s*steps:\s*\d+%\|[^\r\n]*?\|\s*(\d+)\s*/\s*(\d+)\s*\[([^\r\n\]]*)\]", clean))
    for match in reversed(matches):
        step, total = int(match[1]), int(match[2])
        if total <= 0 or not 0 <= step <= total:
            continue
        timing = re.match(r"(\d+:\d{2}(?::\d{2})?)<([\d:?]+)", match[3])
        loss = re.search(r"\bavr_loss=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(?=[,\s]|$)", match[3], re.I)
        value = float(loss[1]) if loss else None
        return dict(step=step, total=total,
                    eta=timing[2] if timing and "?" not in timing[2] else None,
                    loss=value if value is not None and math.isfinite(value) else None)
    return None


def elapsed_clock(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def training_panel_html(content, tag, revision):
    # Display IDs are transient; restored outputs also need a DOM-level identity.
    return (f'<div data-anima-training-panel="{escape(tag, quote=True)}" '
            f'data-anima-revision="{int(revision)}">{content.data}</div>' + """<script>
(() => {
  const key = '__animaTrainingPanelObserver';
  if (!window[key]) {
    const reconcile = () => {
      const latest = new Map();
      const panels = Array.from(document.querySelectorAll('[data-anima-training-panel]'));
      for (const panel of panels) {
        const name = panel.getAttribute('data-anima-training-panel');
        const previous = latest.get(name);
        if (!previous || Number(panel.getAttribute('data-anima-revision')) >=
                         Number(previous.getAttribute('data-anima-revision'))) {
          latest.set(name, panel);
        }
      }
      for (const panel of panels) {
        if (latest.get(panel.getAttribute('data-anima-training-panel')) !== panel) {
          panel.remove();
        }
      }
    };
    const observer = new MutationObserver(reconcile);
    observer.observe(document.body, {childList: true, subtree: true});
    window[key] = {observer, reconcile};
  }
  window[key].reconcile();
})();
</script>""")


class TaggedTrainingDisplay:
    """Update in place; reserve tagged replacement for terminal cleanup."""
    def __init__(self, output, tag, content):
        self.output = output
        self.tag = tag
        self.revision = 0
        from IPython.display import display
        with self.output.use_tags([self.tag]):
            self.handle = display(self.wrap(content), display_id=True)

    def wrap(self, content):
        from IPython.display import HTML
        self.revision += 1
        return HTML(training_panel_html(content, self.tag, self.revision))

    def update(self, content):
        with self.output.use_tags([self.tag]):
            self.handle.update(self.wrap(content))

    def replace(self, content):
        from IPython.display import display
        with self.output.use_tags([self.tag]):
            self.output.clear(wait=True, output_tags=[self.tag])
            self.handle = display(self.wrap(content), display_id=True)


def training_display(content, tag):
    from IPython.display import display
    try:
        from google.colab import output
    except ModuleNotFoundError as exc:
        if exc.name not in {'google', 'google.colab'}:
            raise
        return display(content, display_id=True)
    return TaggedTrainingDisplay(output, tag, content)


class ColabOutput:
    def __init__(self, summary=""):
        from IPython.display import HTML
        self.started = time.monotonic()
        self.last_render = self.started
        self.progress_at = None
        self.progress = None
        self.state = "running"
        self.message = ui_text('学習の準備を開始します。', 'Preparing to train.')
        self.tail = ""
        self.training_tail = ""
        self.output_tag = 'anima-training-' + uuid4().hex
        self.detail_sections = {ui_text('学習設定', 'Training settings'): summary} if summary else {}
        self.details_handle = training_display(HTML(self.render_details()), self.output_tag + '-details') if summary else None
        self.status_handle = training_display(HTML(training_progress_html(self.render(self.started))), self.output_tag + '-progress')
        self.log_handle = training_display(HTML(""), self.output_tag + '-logs')
        globals()['_anima_training_output'] = self

    def render_details(self):
        content = "".join(f"<h4>{ui_html(title)}</h4>{html}" for title, html in self.detail_sections.items())
        return training_details_html(ui_text('学習の詳細', 'Training details'), content)

    def refresh_language(self):
        from IPython.display import HTML
        if self.details_handle is not None:
            self.details_handle.update(HTML(self.render_details()))
        self.tick(force=True)
        if self.state != 'running':
            tail = self.tail if self.tail == self.training_tail else self.training_tail + "\n" + self.tail
            self.log_handle.update(HTML(training_details_html(
                ui_text('詳細ログ（末尾）', 'Detailed logs (tail)'), '<pre>' + escape(tail[-12000:]) + '</pre>')))

    def details(self, title, content):
        from IPython.display import HTML
        self.detail_sections[title] = content
        # Only setup discoveries update this single panel, never the progress timer.
        html = HTML(self.render_details())
        if self.details_handle is None:
            self.details_handle = training_display(html, self.output_tag + '-details')
        else:
            self.details_handle.update(html)

    def status(self, text, *, state=None):
        from IPython.display import HTML
        self.message = str(text)
        if state is not None:
            if state not in {"complete", "stopped", "error"}:
                raise ValueError(ui_text('未対応の終了状態です。', 'Unsupported terminal state.'))
            self.state = state
        self.tick(force=True, finalize=state is not None)
        if state is not None:
            # Render once so the user's expanded/collapsed choice is preserved.
            tail = self.tail if self.tail == self.training_tail else self.training_tail + "\n" + self.tail
            self.log_handle.update(HTML(training_details_html(
                ui_text('詳細ログ（末尾）', 'Detailed logs (tail)'), "<pre>" + escape(tail[-12000:]) + "</pre>")))

    def log(self, text):
        self.tail = str(text)[-12000:]
        progress = parse_training_progress(self.tail)
        if progress is not None:
            self.training_tail = self.tail
        if progress is not None and progress != self.progress:
            self.progress = progress
            self.progress_at = time.monotonic()
        self.tick()

    def tick(self, force=False, finalize=False):
        from IPython.display import HTML
        now = time.monotonic()
        if not force and (self.state != "running" or now - self.last_render < 1.0):
            return
        content = HTML(training_progress_html(self.render(now)))
        if finalize and isinstance(self.status_handle, TaggedTrainingDisplay):
            self.status_handle.replace(content)
        else:
            self.status_handle.update(content)
        self.last_render = now

    def render(self, now):
        complete = self.state == "complete"
        running = self.state == "running"
        progress = self.progress
        ratio = min(progress['step'] / progress['total'], .999) if progress else 0
        if complete:
            ratio = 1
        eta = ui_text('計測中', 'Estimating')
        if progress and progress['eta']:
            eta = progress['eta']
            if self.progress_at is not None and now - self.progress_at > 60:
                eta += ui_text('（更新待ち）', ' (Waiting for update)')
        if progress and progress['step'] == progress['total']:
            eta = ui_text('保存・終了処理中', 'Saving and finishing')
        if not running:
            eta = ui_text('完了', 'Complete') if complete else "—"
        loss = format(progress['loss'], '.6g') if progress and progress['loss'] is not None else "—"
        readout = f"{ratio * 100:.1f}%" if progress or complete else ui_text('準備中', 'Preparing')
        if self.state in {"stopped", "error"}:
            readout = (ui_text('停止', 'Stopped') if self.state == "stopped" else ui_text('エラー', 'Error')) + " · " + readout
        metrics = "\n\n".join(
            f"{label}：{value}"
            for label, value in ((ui_text('経過時間（準備を含む）', 'Elapsed time (including setup)'), elapsed_clock(now - self.started)),
                                 (ui_text('学習の残り時間（推定）', 'Estimated time remaining'), eta), (ui_text('進捗', 'Progress'), readout), ("avr_loss", loss)))
        note = (ui_text('残り時間は学習ログの推定値です。保存処理の時間は含みません。詳細ログは終了・停止・エラー時に表示します。', 'Remaining time is estimated from the training log and excludes saving. Detailed logs appear after completion, stop or error.')) if running else ""
        return f"{metrics}\n\n{ui_text('状態', 'Status')}：{ui_translate(self.message)}" + (f"\n\n{note}" if note else "")
