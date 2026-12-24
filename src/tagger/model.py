# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
from __future__ import annotations
from ui_i18n import ui_text

import hashlib
import json
import re
import time
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

_TAG_DICTIONARY_JSON = Path(__file__).with_name("captioner_tag_dictionary.json").read_text(encoding="utf-8")

TAG_DICTIONARY_NOTICE = """Tag list adapted from DominikDoom/a1111-sd-webui-tagcomplete.
MIT License
Copyright (c) 2022 Dominik Reh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np
from image_worker import captioner_images, require_captioner_image

WD_SOURCE = 'wd_eva02_large_v3'
DEFAULT_THRESHOLD = 0.35
DEFAULT_CHARACTER_THRESHOLD = 0.85
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
PAGE_SIZE = 5
DEFAULT_ROOT = Path("/content/drive/MyDrive/loras_storage")
MODEL_DIRECTORIES = ('CLIP', 'Checkpoint', 'VAE')


def _validate_character_threshold(value) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        threshold = float('nan')
    if not np.isfinite(threshold) or not 0.01 <= threshold <= 0.99:
        raise ValueError(ui_text('WDキャラクターしきい値は0.01〜0.99です。', 'WD character threshold must be between 0.01 and 0.99.'))
    return threshold


_WEIGHT = re.compile(r':\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')


def _literal_colons(text):
    """Find dictionary tag names before interpreting their numeric suffixes."""
    positions = set()
    for field in re.finditer(r'[^,\r\n]+', text):
        raw = field.group()
        if ':' not in raw:
            continue
        key = _tag_dictionary_key(raw).lstrip(' ([')
        literal = _NUMERIC_TAG_LITERAL.match(key)
        if literal:
            count = literal.group().count(':')
            for colon in re.finditer(':', raw):
                positions.add(field.start() + colon.start())
                count -= 1
                if not count:
                    break
    return positions


def clean_tag_text(text: str) -> str:
    """Remove numeric weights while preserving punctuation in registered tag names."""
    if ':' not in text:
        return text
    literal_colons = _literal_colons(text)
    keep = bytearray(b'\1') * len(text)
    brackets, index = [], 0
    pairs = {')': '(', ']': '['}
    while index < len(text):
        char = text[index]
        if char in '([':
            brackets.append((char, index))
        elif char in ')]':
            if brackets and brackets[-1][0] == pairs[char]:
                brackets.pop()
            else:
                brackets.clear()
        elif char == ':' and index not in literal_colons:
            match = _WEIGHT.match(text, index)
            if match:
                end = match.end()
                after = end
                while after < len(text) and text[after].isspace():
                    after += 1
                close = text[after:after + 1]
                if close in pairs and brackets and brackets[-1][0] == pairs[close]:
                    _, opening = brackets.pop()
                    keep[opening] = 0
                    keep[index:after + 1] = b'\0' * (after + 1 - index)
                    index = after + 1
                    continue
                if (after == len(text) or close in '.,\n\r'
                        or '\n' in text[end:after] or '\r' in text[end:after]):
                    keep[index:end] = b'\0' * (end - index)
                    index = end
                    continue
        index += 1
    return ''.join(char for char, retained in zip(text, keep) if retained)


def caption_tag(tag: str) -> str:
    value = re.sub(r'\s+', ' ', clean_tag_text(tag or '').replace('_', ' ')).strip()
    start, end = 0, len(value)
    while end - start > 1 and (value[start], value[end - 1]) in (('(', ')'), ('[', ']')):
        start, end = start + 1, end - 1
        while start < end and value[start].isspace():
            start += 1
        while end > start and value[end - 1].isspace():
            end -= 1
    return value[start:end]


def normalize_tag(tag: str) -> str:
    return caption_tag(tag).lower()


def parse_tag_text(value: str | None) -> list[str]:
    if not value:
        return []
    parts = re.split(r"[.,\n\r]", clean_tag_text(value))
    result, seen = [], set()
    for part in parts:
        tag = normalize_tag(part.strip().strip("."))
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def safe_project_name(name: str) -> str:
    if not isinstance(name, str) or not name or name != name.strip() or name in (".", ".."):
        raise ValueError(ui_text('LoRA名を入力してください。前後の空白は使えません。', 'Enter a LoRA name without leading or trailing spaces.'))
    if len(name) > 80 or name.endswith('.') or re.search(r'[<>:"/\\|?*\x00-\x1f]', name):
        raise ValueError(ui_text('LoRA名は80文字以内で、パス区切り・禁止記号を除いてください。', 'Use at most 80 characters without path separators or forbidden symbols.'))
    if name.casefold() in {'anima_official_models', 'training', 'te', 'clip', 'checkpoint', 'vae'}:
        raise ValueError(ui_text('その名前は保存先の共通フォルダー用に予約されています。', 'This name is reserved for a shared storage folder.'))
    return name


def parse_triggers(value: str) -> list[str]:
    if not isinstance(value, str) or '\n' in value or '\r' in value:
        raise ValueError(ui_text('トリガーワードは1行にし、複数ならカンマで区切ってください。', 'Enter trigger words on one line, separated by commas.'))
    return list(dict.fromkeys(caption_tag(t) for t in clean_tag_text(value).split(',') if caption_tag(t)))


def _tag_dictionary_key(tag: str) -> str:
    """Keep literal punctuation in dictionary tags such as time and face tags."""
    key = re.sub(r'\s+', ' ', tag.replace('_', ' ')).strip().lower()
    return key.replace(r'\(', '(').replace(r'\)', ')')


def _load_tag_dictionary(data):
    categories = {"appearance", "outfit", "pose", "composition", "background", "style", "meta"}
    if not isinstance(data, dict) or any(not isinstance(tag, str) or not isinstance(category, str)
                                       or category not in categories for tag, category in data.items()):
        raise ValueError("Invalid bundled tag classification dictionary.")
    result = {}
    for tag, category in data.items():
        key = _tag_dictionary_key(tag)
        if not key or key in result:
            raise ValueError("Empty or duplicate bundled tag.")
        result[key] = category
    return result


_TAG_DICTIONARY = _load_tag_dictionary(json.loads(_TAG_DICTIONARY_JSON))
del _TAG_DICTIONARY_JSON

# Only these dictionary entries can be mistaken for numeric prompt weights.
_NUMERIC_TAG_LITERAL = re.compile(
    '(?:' + '|'.join(re.escape(tag) for tag in sorted(
        (tag for tag in _TAG_DICTIONARY if _WEIGHT.search(tag)), key=len, reverse=True
    )) + r')(?=\s*(?:$|[)\]]|:[\s+\d.\-]))'
)


def marker_category(tag: str) -> str:
    category = _TAG_DICTIONARY.get(_tag_dictionary_key(tag or ''))
    if category is not None:
        return category
    return _TAG_DICTIONARY.get(_tag_dictionary_key(normalize_tag(tag)), "meta")


@dataclass
class TagItem:
    name: str
    score: float | None = None
    marker: str = "meta"
    source: str = WD_SOURCE


@dataclass
class ImageRecord:
    file: str
    width: int
    height: int
    tags: list[TagItem]
    dirty: bool = False
    error: str | None = None
    fingerprint: str = ""
    reviewed: bool = False
    caption_digest: str | None = None


class WDEVA02Large:
    """WD's official ONNX format: white padding, BGR NHWC, probabilities."""
    repo = 'SmilingWolf/wd-eva02-large-tagger-v3'
    files = ('model.onnx', 'selected_tags.csv')
    revision = 'b25b82a03f7282e41aa2f257a52c7583b710bd1c'
    file_hashes = {
        'model.onnx': '9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc',
        'selected_tags.csv': '298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217',
    }
    source = WD_SOURCE

    def __init__(self, threshold: float = DEFAULT_THRESHOLD,
                 character_threshold: float = DEFAULT_CHARACTER_THRESHOLD):
        self.threshold = float(threshold)
        self.character_threshold = float(character_threshold)
        self.model_dir: Path | None = None
        self.session = None
        self.input_name = None
        self.output_name = None
        self.image_size = 448
        self.id_to_tag: dict[int, str] = {}
        self.providers: list[str] = []
        self.batch_size = 4
        self.fixed_batch = None

    def download(self, cache_dir: str | Path | None = None) -> Path:
        os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
        cache_dir = str(cache_dir) if cache_dir else None
        paths = {}
        os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
        os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
        for filename in self.files:
            for attempt in range(3):
                try:
                    path = Path(hf_hub_download(repo_id=self.repo, filename=filename, cache_dir=cache_dir,
                                              revision=self.revision, token=False, endpoint='https://huggingface.co',
                                              force_download=attempt > 0))
                    self._verify_file(path, filename)
                    paths[filename] = path
                    break
                except Exception as exc:
                    code = getattr(getattr(exc, 'response', None), 'status_code', None)
                    if code in (401, 403, 404) or attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        directory = paths["model.onnx"].parent
        if any(path.parent != directory for path in paths.values()):
            raise ValueError(ui_text('モデル本体とタグ一覧の保存先が一致しません。再実行してください。', 'The model and tag list are in different folders. Run again.'))
        self.model_dir = directory
        return self.model_dir

    def _verify_file(self, path: Path, filename: str) -> None:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != self.file_hashes[filename]:
            raise ValueError(ui_text('{0} が固定版のハッシュと一致しません。モデルを再取得してください。', '{0} does not match the pinned hash. Download the model again.', filename))

    def load(self, cache_dir: str | Path | None = None) -> None:
        if self.session is not None:
            return
        if self.model_dir is None or not (self.model_dir / "model.onnx").exists():
            self.download(cache_dir)
        else:
            try:
                for filename in self.files:
                    self._verify_file(self.model_dir / filename, filename)
            except (OSError, ValueError):
                self.model_dir = None
                raise

        self._load_labels()

        import onnxruntime as ort
        # Colab's PyTorch brings matching CUDA/cuDNN libraries into the process.
        try:
            import torch
        except ImportError:
            pass
        available = ort.get_available_providers()
        requested = (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else []) + ["CPUExecutionProvider"]
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        try:
            self.session = ort.InferenceSession(str(self.model_dir / "model.onnx"), providers=requested)
        except Exception as exc:
            if 'CUDAExecutionProvider' not in requested:
                raise
            warnings.warn(ui_text('GPUモデル読込に失敗したためCPUへ切替: {0}', 'GPU model loading failed; using CPU: {0}', type(exc).__name__))
            self.session = ort.InferenceSession(str(self.model_dir / "model.onnx"), providers=['CPUExecutionProvider'])
        self.providers = self.session.get_providers()
        if 'CUDAExecutionProvider' not in self.providers:
            warnings.warn(ui_text('CPUでタグ付けします。GPUランタイムとCUDA/cuDNNの対応を確認してください。', 'Tagging on CPU. Check the GPU runtime and CUDA/cuDNN compatibility.'))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        shape = self.session.get_inputs()[0].shape
        try:
            self._validate_input(shape)
        except Exception:
            self.session = None
            raise
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None
        if self.fixed_batch:
            self.batch_size = self.fixed_batch

    def _tag_indices(self, scores, threshold, character_threshold):
        # WD returns probabilities. Only general and character tags belong in captions.
        general = (self.categories == 0) & (scores >= threshold)
        characters = (self.categories == 4) & (scores >= character_threshold)
        return np.flatnonzero(general | characters)

    def _load_labels(self):
        import csv
        with (self.model_dir/'selected_tags.csv').open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(ui_text('WDのタグ一覧が空です。', 'The WD tag list is empty.'))
        self.id_to_tag = {i: row['name'] for i,row in enumerate(rows)}
        self.categories = np.asarray([int(row['category']) for row in rows])

    def _validate_input(self, shape):
        if (len(shape) != 4 or type(shape[1]) is not int or shape[1] <= 0
                or shape[1] != shape[2] or shape[3] != 3):
            raise ValueError(ui_text('未対応のWD ONNX入力形状です。', 'Unsupported WD ONNX input shape.'))
        self.image_size = shape[1]

    def preprocess(self, pixels):
        rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(self.image_size, self.image_size, 3)
        return np.ascontiguousarray(rgb.astype(np.float32)[None,:,:,::-1])

    def predict(self, image_path: Path, threshold: float | None = None,
                character_threshold: float | None = None) -> list[TagItem]:
        return self.predict_batch([image_path], threshold, character_threshold)[0]

    def predict_batch(self, image_paths: list[Path], threshold: float | None = None,
                      character_threshold: float | None = None) -> list[list[TagItem]]:
        character_threshold = _validate_character_threshold(
            self.character_threshold if character_threshold is None else character_threshold)
        threshold = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(threshold) or not 0.01 <= threshold <= 0.99:
            raise ValueError(ui_text('しきい値は0.01〜0.99です。', 'Threshold must be between 0.01 and 0.99.'))
        self.load()
        output = []
        offset = 0
        while offset < len(image_paths):
            chunk = image_paths[offset:offset + self.batch_size]
            tensors = [self.preprocess(require_captioner_image(item)['pixels'])
                       for item in captioner_images(chunk, 'wd', size=self.image_size)]
            if self.fixed_batch:
                tensors += [tensors[-1]] * (self.fixed_batch - len(tensors))
            tensor = np.concatenate(tensors)
            try:
                raw = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
            except Exception as exc:
                oom = any(word in str(exc).lower() for word in ('out of memory', 'alloc', 'cuda_error_out_of_memory'))
                if oom and not self.fixed_batch and self.batch_size > 1:
                    self.batch_size = max(1, self.batch_size // 2)
                    continue
                if oom and 'CUDAExecutionProvider' in self.providers:
                    self.session.set_providers(['CPUExecutionProvider'])
                    self.providers = self.session.get_providers()
                    warnings.warn(ui_text('GPUメモリ不足のためCPUへ切替しました。', 'GPU memory exhausted; switched to CPU.'))
                    continue
                raise
            if raw.shape != (len(tensors), len(self.id_to_tag)) or not np.isfinite(raw).all():
                raise ValueError(ui_text('モデルの出力形状または数値が不正です。', 'Invalid model output shape or values.'))
            if np.any(raw < 0) or np.any(raw > 1):
                raise ValueError(ui_text('WDの出力が確率の範囲外です。', 'WD output is outside the probability range.'))
            for scores in raw[:len(chunk)]:
                indices = self._tag_indices(scores, threshold, character_threshold)
                indices = indices[np.argsort(scores[indices])[::-1]]
                tags, seen = [], set()
                for i in indices:
                    name = normalize_tag(self.id_to_tag[int(i)])
                    if name and name not in seen:
                        tags.append(TagItem(name, float(scores[i]), marker_category(name), self.source))
                        seen.add(name)
                output.append(tags)
            offset += len(chunk)
        return output
