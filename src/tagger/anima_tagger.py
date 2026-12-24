# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Project/review operations. Images are read-only; captions require explicit save."""
from __future__ import annotations
from project_layout import training_folder
from ui_i18n import ui_config, ui_text, ui_set_language, ui_get_language, ui_pair, ui_response, ui_redact, ui_display_settings

import copy
import hashlib
import json
import math
import os
import re
import tempfile
import shutil
import stat
import warnings
import threading
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from image_worker import captioner_images, require_captioner_image

from model import (DEFAULT_ROOT, DEFAULT_THRESHOLD, DEFAULT_CHARACTER_THRESHOLD, PAGE_SIZE, SUPPORTED_EXTS, MODEL_DIRECTORIES, caption_tag, clean_tag_text,
                   WDEVA02Large, ImageRecord, TagItem, marker_category,
                   normalize_tag, parse_tag_text, parse_triggers, safe_project_name)


MAX_CAPTION_BYTES = 1024 * 1024

RELATED_TAG_TERMS = set('hair eye eyebrow eyelash ear tail wing horn mouth face skin nail shirt dress skirt pants shorts shoes socks gloves hat ribbon swimsuit background lighting shading theme'.split())
RELATED_TAG_ALIASES = {'eyes': 'eye', 'eyebrows': 'eyebrow', 'eyelashes': 'eyelash', 'ears': 'ear',
                       'tails': 'tail', 'wings': 'wing', 'horns': 'horn', 'nails': 'nail',
                       'shirts': 'shirt', 'dresses': 'dress', 'skirts': 'skirt', 'ribbons': 'ribbon'}


CATEGORY_CODES = {'T': 'trigger', 'A': 'appearance', 'O': 'outfit', 'P': 'pose',
                  'C': 'composition', 'B': 'background', 'S': 'style', 'M': 'meta'}


def parse_tag_additions(text, *, batch=False):
    additions = {}
    for part in text.split(','):
        part = part.strip()
        code = part[:1] if part[:1] in CATEGORY_CODES and part[1:2] in (':', '：') else None
        if code:
            names = [caption_tag(part[2:])]
        elif batch:
            names = parse_tag_text(part)
        else:
            names = [normalize_tag(part)]
        for name in names:
            key = normalize_tag(name)
            if key and (code or key not in additions):
                additions[key] = (name, code)
    return additions


def tags_after_addition(tags, additions, triggers):
    result = list(tags)
    positions = {normalize_tag(tag.name): i for i, tag in enumerate(result)}
    for key, (name, code) in additions.items():
        if key in positions:
            index = positions[key]
            if code and result[index].marker != CATEGORY_CODES[code]:
                result[index] = replace(result[index], marker=CATEGORY_CODES[code])
        else:
            marker = CATEGORY_CODES[code] if code else ('trigger' if key in triggers else marker_category(name))
            positions[key] = len(result)
            result.append(TagItem(triggers.get(key, name), marker=marker, source='user'))
    if any(code == 'T' for _, code in additions.values()):
        result.sort(key=lambda tag: tag.marker != 'trigger')
    return result


def tags_after_removal(tags, remove_tags, mode='exact', triggers=()):
    if mode not in ('exact', 'related'):
        raise ValueError(ui_text('対象の指定が不正です。', 'Invalid target selection.'))
    def words(tag):
        return {RELATED_TAG_ALIASES.get(word, word) for word in re.findall(r'[^\W_]+', normalize_tag(tag))}
    protected = {normalize_tag(tag) for tag in triggers}
    protected.update(normalize_tag(tag.name) for tag in tags if tag.marker == 'trigger')
    removes = {normalize_tag(tag) for tag in remove_tags}
    if mode == 'exact' or not removes:
        return [tag for tag in tags if normalize_tag(tag.name) not in removes]
    anchors = set()
    for name in removes - protected:
        anchors.update(words(name) & RELATED_TAG_TERMS)
    return [tag for tag in tags if normalize_tag(tag.name) not in removes and
            (normalize_tag(tag.name) in protected or not anchors.intersection(words(tag.name)))]


def redact_error_text(text, private_paths=()):
    """Mask display-only error text; never modify paths, captions or credentials."""
    text = str(text)
    text = re.sub(r'https?://[^\s<>\"\']+',
                  lambda m: ui_text('[URL非表示]', '[URL hidden]') if any(mark in m[0] for mark in ('?', '#', '@')) else m[0], text)
    text = re.sub(r'(?i)\b(?:(?:proxy-)?authorization|(?:set-)?cookie)[\"\']?\s*[:=][^\r\n]*',
                  ui_text('認証ヘッダー: [非表示]', 'Authorization header: [hidden]'), text)
    text = re.sub(r'(?i)\b(Bearer|Basic)\s+[^\s\"\']+', ui_text('\\1 [非表示]', '\\1 [hidden]'), text)
    text = re.sub(r'\b(?:hf_[A-Za-z0-9]{6,}|gh[pousr]_[A-Za-z0-9]{6,}|github_pat_[A-Za-z0-9_]{6,})\b',
                  ui_text('[トークン非表示]', '[token hidden]'), text)
    text = re.sub(r'''(?ix)(["']?(?:access_token|refresh_token|api[_-]?key|hf_token|token|password|secret)["']?\s*[:=]\s*)
                     (?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;"']+)''', ui_text('\\1[非表示]', '\\1[hidden]'), text)
    paths = r'(?:/content/drive/|/home/|/Users/|(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\\s]+\\)'
    text = re.sub(r'(["\'])' + paths + r'[^\r\n]*?\1', lambda m: m[1] + ui_text('[個人パス非表示]', '[private path hidden]') + m[1], text)
    text = re.sub(paths + r'[^\r\n\"\'<>]*', ui_text('[個人パス非表示]', '[private path hidden]'), text)
    for path in sorted({str(p) for p in private_paths if p is not None and str(p)}, key=len, reverse=True):
        text = text.replace(path, ui_text('[指定パス非表示]', '[selected path hidden]'))
    return re.sub(r'(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', ui_text('[メール非表示]', '[email hidden]'), text)


def check_caption_size(size):
    if size > MAX_CAPTION_BYTES:
        raise ValueError(ui_text('txtが大きすぎます（上限1MiB）。既存ファイルは変更しません。', 'txt exceeds the 1 MiB limit. The existing file is unchanged.'))


def check_caption_file(path, info):
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(ui_text('TXTの場所に通常のファイルがありません：{0}', 'The txt path is not a regular file: {0}', path.name))
    check_caption_size(info.st_size)


def read_caption_bytes(path: Path) -> bytes:
    def open_caption(name, flags):
        return os.open(name, flags | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))

    with open(path, 'rb', opener=open_caption) as handle:
        check_caption_file(path, os.fstat(handle.fileno()))
        raw = handle.read(MAX_CAPTION_BYTES + 1)
    check_caption_size(len(raw))
    return raw


def caption_digest(path):
    try:
        raw = read_caption_bytes(path)
    except FileNotFoundError:
        return None
    return hashlib.sha256(raw).hexdigest()


def digest(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def create_caption(path: Path, content: bytes) -> None:
    created = None
    try:
        with path.open('xb') as handle:
            created = os.fstat(handle.fileno())
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        if created is not None:
            try:
                if os.path.samestat(created, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise


def atomic_write(path: Path, text: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.anima-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(text.encode('utf-8') if isinstance(text,str) else text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


class AnimaTaggerApp:
    def __init__(self, root: Path | str = DEFAULT_ROOT, tagger=None):
        self.root = Path(root).expanduser()
        if not self.root.is_absolute():
            raise ValueError(ui_text('保存先は絶対パスにしてください。', 'Specify an absolute storage path.'))
        self.root = self.root.resolve()
        self.project_name = self.project_dir = self.dataset_dir = self.cache_dir = None
        self.records: dict[str, ImageRecord] = {}
        self.tagger = tagger or WDEVA02Large()
        self.options = dict(trigger_word='', exclude_text='', threshold=DEFAULT_THRESHOLD, character_threshold=DEFAULT_CHARACTER_THRESHOLD)
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.job = dict(running=False, done=0, total=0, success=0, failed=[], skipped=0, error=None, cancelled=False)
        self.worker = None
        self.undo_stack = []
        self.thumbnails = {}
        # Large model weights are shared between projects on the runtime's local disk.
        self.model_cache = Path(tempfile.gettempdir()) / 'anima_tagger_models'
        self.started_at = None
        self.finished_at = None

    def _idle(self):
        if self.job['running']:
            raise ValueError(ui_text('タグ付け中です。完了してから操作してください。', 'Tagging is running. Wait for completion before continuing.'))

    def _error(self, exc):
        return ui_redact(exc, lambda text: redact_error_text(text, (self.root, self.project_dir, self.dataset_dir, self.cache_dir)))

    def mount_drive(self):
        try:
            from google.colab import drive
        except ImportError:
            if str(self.root).startswith('/content/drive/'):
                raise RuntimeError(ui_text('この保存先はColabのGoogle Drive接続が必要です。', 'This storage folder requires a Google Drive connection in Colab.'))
        else:
            if not Path('/content/drive/MyDrive').is_dir():
                drive.mount('/content/drive')
            if not Path('/content/drive/MyDrive').is_dir():
                raise RuntimeError(ui_text('Google Driveへ接続できませんでした。', 'Could not connect to Google Drive.'))
        return dict(ok=True, root=str(self.root))

    def _inside(self, path: Path, root: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()) or resolved == root.resolve():
            raise ValueError(ui_text('プロジェクト外部を参照するパスは使用できません。', 'Paths outside the project are not allowed.'))
        return resolved

    def _display_settings_path(self):
        path = self.root / '.anima_captioner' / 'ui_settings.json'
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError(ui_text('表示設定の形式を確認してください。', 'Check the display settings format.'))
        return self._inside(path, self.root)

    def load_display_settings(self):
        path = self._display_settings_path()
        if not path.exists():
            return dict(ok=True, values=dict(ui_language='ja', ui_theme='light'))
        try:
            if not path.is_file() or path.stat().st_size > 16384:
                raise ValueError('invalid size')
            with path.open('rb') as handle:
                raw = handle.read(16385)
            if len(raw) > 16384:
                raise ValueError('invalid size')
            data = json.loads(raw)
            if not isinstance(data, dict) or set(data) != {'version', 'values'} or data['version'] != 1:
                raise ValueError('invalid version')
            return dict(ok=True, values=ui_display_settings(data['values']))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(ui_text('表示設定の形式を確認してください。', 'Check the display settings format.')) from exc

    def apply_display_settings(self, values):
        with self.lock:
            self._idle()
            values = ui_display_settings(values)
            self.load_display_settings()
            atomic_write(self._display_settings_path(), json.dumps(dict(version=1, values=values), ensure_ascii=False))
            return dict(ok=True, values=values)

    def _open(self, project_name: str, create: bool):
        with self.lock:
            self._idle()
            self.mount_drive()
            name = safe_project_name(project_name)
            folder = training_folder(self.root, name)
            training = folder.resolve()
            project_path = folder / name
            project = self._inside(training / name, training)
            legacy = self._inside(self.root / name, self.root)
            if (project/'dataset').is_dir() and (legacy/'dataset').is_dir():
                raise ValueError(ui_text('新旧両方の構成に同名のdatasetがあります。LoRA名を分けてください。', 'Both legacy and current layouts contain this dataset. Use distinct LoRA names.'))
            if (legacy/'dataset').is_dir() and not project.exists():
                project = legacy
                project_path = self.root / name
            paths = {n: self._inside(project / n, project) for n in ('dataset', 'output', 'logs', '.anima_tagger')}
            for path in paths.values():
                if path.exists() and not path.is_dir():
                    raise ValueError(ui_text('フォルダーの場所にファイルがあります: {0}', 'A file occupies a folder location: {0}', path.name))
            if not create and not paths['dataset'].is_dir():
                raise FileNotFoundError(ui_text('datasetが見つかりません: {0}', 'Dataset not found: {0}', paths['dataset']))
            if create:
                shared = [self._inside(self.root / n, self.root) for n in MODEL_DIRECTORIES] + [training]
                for path in shared:
                    if path.exists() and not path.is_dir():
                        raise ValueError(ui_text('共通フォルダーの場所にファイルがあります: {0}', 'A file occupies a shared folder location: {0}', path.name))
                for path in shared:
                    path.mkdir(parents=True, exist_ok=True)
                for key, path in paths.items():
                    if key != '.anima_tagger':
                        path.mkdir(parents=True, exist_ok=True)
            # Reset even when a new project has no cache.
            self.project_name, self.project_dir = name, project
            self.project_path = project_path
            self.dataset_dir, self.cache_dir = paths['dataset'], paths['.anima_tagger']
            self.review_page = 0
            self.records, self.undo_stack, self.thumbnails = {}, [], {}
            self.options = dict(trigger_word='', exclude_text='', threshold=DEFAULT_THRESHOLD, character_threshold=DEFAULT_CHARACTER_THRESHOLD)
            return dict(ok=True, project_name=name, dataset_dir=str(paths['dataset']), root=str(self.root), options=self.options, legacy_layout=project == legacy or folder.name == 'training')

    def unsaved_edits(self):
        with self.lock:
            return dict(ok=True, pending=any(record.dirty for record in self.records.values()))

    def create_project(self, project_name):
        return self._open(project_name, True)

    def set_existing_project(self, project_name):
        return self._open(project_name, False)

    def _require_project(self):
        if self.dataset_dir is None:
            raise ValueError(ui_text('先にプロジェクトを作成するか、既存プロジェクトを開いてください。', 'Create or open a project first.'))
        try:
            same_folders = (self.project_path.resolve(strict=True) == self.project_dir
                            and (self.project_dir / 'dataset').resolve(strict=True) == self.dataset_dir
                            and (self.project_dir / '.anima_tagger').resolve() == self.cache_dir)
        except (OSError, RuntimeError):
            same_folders = False
        if not same_folders:
            raise ValueError(ui_text('フォルダーの参照先を確認できません。「既存フォルダーを開く」でもう一度開いてください。',
                                     'Check the folder location, then click Open existing folder again.'))

    def _image(self, name):
        self._require_project()
        if not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError(ui_text('画像名が不正です。', 'Invalid image filename.'))
        if Path(name).suffix.lower() not in SUPPORTED_EXTS:
            raise ValueError(ui_text('未対応の画像形式です。', 'Unsupported image format.'))
        return self._inside(self.dataset_dir / name, self.dataset_dir)

    def _caption_paths(self):
        self._require_project()
        paths = {}
        for path in self.dataset_dir.iterdir():
            if path.suffix.lower() == '.txt':
                paths.setdefault(path.stem.casefold(), []).append(path)
        return paths

    def _caption(self, name, captions=None):
        self._image(name)
        image = self.dataset_dir / name
        captions = self._caption_paths() if captions is None else captions
        matches = captions.get(image.stem.casefold(), [])
        if len(matches) > 1:
            raise ValueError(ui_text('同じ画像に対応するTXTが複数あります。TXTの名前を確認してください。', 'Multiple txt files match one image. Check the filenames.'))
        path = matches[0] if matches else image.with_suffix('.txt')
        try:
            info = path.lstat()
        except FileNotFoundError:
            return path
        check_caption_file(path, info)
        return path

    def list_image_paths(self):
        self._require_project()
        return sorted((p for p in self.dataset_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS and p.is_file()),
                      key=lambda p: (p.name.casefold(), p.name))

    def scan_images(self):
        with self.lock:
            self._idle()
            paths = self.list_image_paths()
            if not paths:
                raise ValueError(ui_text('datasetにPNG/JPG/JPEG/WEBP画像を入れてください。', 'Place PNG/JPG/JPEG/WEBP images in dataset.'))
            counts = Counter(p.stem.casefold() for p in paths)
            captions = self._caption_paths()
            records, items, failed = {}, [], []
            eligible = []
            for path in paths:
                name = path.name
                try:
                    image = self._image(name)
                    txt = self._caption(name, captions)
                    if counts[path.stem.casefold()] > 1:
                        raise ValueError(ui_text('同じbasenameの画像が複数あります。txt保存先が重複するため画像名を変更してください。', 'Images share a base filename and would use the same txt. Rename the images.'))
                    fingerprint = digest(image)
                    rec = self.records.get(name)
                    cached = bool(rec and rec.fingerprint == fingerprint and not rec.error)
                    eligible.append((name, image, txt, fingerprint, rec, cached))
                except Exception as exc:
                    records[name] = ImageRecord(name, 0, 0, [], error=self._error(exc))
                    failed.append(dict(file=name, error=self._error(exc)))
            pending = [item for item in eligible if not item[5]]
            checked = dict(zip((item[0] for item in pending), captioner_images([item[1] for item in pending])))
            for name, image, txt, fingerprint, rec, cached in eligible:
                try:
                    if cached:
                        w, h = rec.width, rec.height
                    else:
                        result = require_captioner_image(checked[name])
                        w, h = result['width'], result['height']
                    # A new scan reuses image dimensions and starts a fresh review.
                    records[name] = ImageRecord(name, w, h, [], False, None, fingerprint, False, caption_digest(txt))
                    orientation = 'square' if w == h else ('portrait' if h > w else 'landscape')
                    items.append(dict(file=name, width=w, height=h, orientation=orientation, small=min(w,h)<512,
                                      has_caption=txt.is_file()))
                except Exception as exc:
                    records[name] = ImageRecord(name, 0, 0, [], error=self._error(exc))
                    failed.append(dict(file=name, error=self._error(exc)))
            self.records = records
            self.review_page = 0
            self.undo_stack.clear()
            self.thumbnails.clear()
            return dict(ok=True, count=len(items), total=len(paths), failed=failed,
                        existing_txt=sum(i['has_caption'] for i in items),
                        missing_txt=sum(not i['has_caption'] for i in items),
                        summary={**{o: sum(i['orientation']==o for i in items) for o in ('square','portrait','landscape')},
                                 'small': sum(i['small'] for i in items)})

    def load_existing_captions(self, trigger_word=''):
        """Explicit TXT import only; never run inference or write dataset files."""
        with self.lock:
            self._idle()
            self._require_project()
            triggers = parse_triggers(trigger_word)
            if not self.records:
                raise ValueError(ui_text('先に「画像を確認する」を押してください。', 'Click Check images first.'))
            loaded, pending, skipped, failed = {}, {}, [], []
            counts = Counter(p.stem.casefold() for p in self.list_image_paths())
            captions = self._caption_paths()
            for name, rec in self.records.items():
                try:
                    if rec.error:
                        raise ValueError(rec.error)
                    image, txt = self._image(name), self._caption(name, captions)
                    if counts[image.stem.casefold()] != 1 or digest(image) != rec.fingerprint:
                        raise ValueError(ui_text('画像の変更・削除・同名衝突があります。画像確認をやり直してください。', 'Images changed, were deleted or have conflicting filenames. Check images again.'))
                    if not txt.exists():
                        pending[name] = replace(rec, tags=[], reviewed=False, dirty=False, caption_digest=None)
                        skipped.append(dict(file=name, reason=ui_text('txtなし', 'No txt file')))
                        continue
                    raw = read_caption_bytes(txt)
                    text = raw.decode('utf-8-sig')
                    words = [caption_tag(part) for part in clean_tag_text(text).replace('\r', ',').replace('\n', ',').split(',')]
                    if not any(words):
                        pending[name] = replace(rec, tags=[], reviewed=False, dirty=False, caption_digest=hashlib.sha256(raw).hexdigest())
                        skipped.append(dict(file=name, reason=ui_text('空のtxt', 'Empty txt file')))
                        continue
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    if caption_digest(txt) != fingerprint:
                        raise ValueError(ui_text('読込中にtxtが変更されました。もう一度読み込んでください。', 'txt changed during reading. Load it again.'))
                    tags, seen = [], set()
                    for word in triggers + words:
                        key = normalize_tag(word)
                        if not key or key in seen:
                            continue
                        seen.add(key)
                        tags.append(TagItem(word, marker='trigger' if word in triggers else marker_category(word), source='txt'))
                    updated = copy.deepcopy(rec)
                    updated.tags, updated.reviewed = tags, True
                    updated.caption_digest = fingerprint
                    updated.dirty = False
                    loaded[name] = updated
                except Exception as exc:
                    failed.append(dict(file=name, error=self._error(exc)))
            if not loaded:
                reasons = '; '.join(f"{x['file']}: {x.get('error') or x['reason']}" for x in failed + skipped)
                raise ValueError(ui_text('読み込める既存txtがありません。', 'No readable existing txt files.') + reasons)
            inferred_trigger = False
            if not triggers and len(loaded) >= 2:
                first = next(iter(loaded.values())).tags[0].name
                key = normalize_tag(first)
                ordinary = {'watermark', 'signature', 'text', 'logo', 'artist name', 'copyright name',
                            'masterpiece', 'best quality', 'high quality', 'normal quality', 'low quality',
                            'worst quality', 'highres', 'absurdres', 'lowres', 'blurry', 'jpeg artifacts',
                            'safe', 'general', 'sensitive', 'questionable', 'explicit', 'rating safe',
                            'rating general', 'rating sensitive', 'rating questionable', 'rating explicit'}
                # Reuse the loaded WD vocabulary without downloading it when opening txt files.
                ordinary.update(normalize_tag(tag) for tag in getattr(self.tagger, 'id_to_tag', {}).values())
                if (marker_category(first) == 'meta' and key not in ordinary
                        and all(normalize_tag(rec.tags[0].name) == key for rec in loaded.values())):
                    triggers = [first]
                    inferred_trigger = True
                    for rec in loaded.values():
                        rec.tags[0].marker = 'trigger'
            self.records = {**pending, **loaded}
            self.undo_stack.clear()
            self.thumbnails.clear()
            self.options['trigger_word'] = ', '.join(triggers)
            return dict(ok=True, loaded=len(loaded), skipped=skipped, failed=failed,
                        trigger_word=self.options['trigger_word'], inferred_trigger=inferred_trigger)

    def start_tagger(self, trigger_word='', exclude_text='', threshold=DEFAULT_THRESHOLD, retag=False, character_threshold=DEFAULT_CHARACTER_THRESHOLD, request_id=None):
        with self.lock:
            self._idle()
            if self.tagger is None:
                raise ValueError(ui_text('現在の保存先の画面でタグ付けしてください。', 'Use the current storage folder’s screen to start tagging.'))
            if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,96}', request_id)):
                raise ValueError('Invalid tagging request ID.')
            if type(retag) is not bool:
                raise ValueError(ui_text('再タグ付けはチェックで指定してください。', 'Use a boolean value for retagging.'))
            triggers = parse_triggers(trigger_word)
            threshold = float(threshold)
            if not math.isfinite(threshold) or not .01 <= threshold <= .99:
                raise ValueError(ui_text('しきい値は0.01〜0.99です。', 'Threshold must be between 0.01 and 0.99.'))
            try:
                character_threshold = float(character_threshold)
            except (TypeError, ValueError):
                character_threshold = float('nan')
            if not math.isfinite(character_threshold) or not .01 <= character_threshold <= .99:
                raise ValueError(ui_text('WDキャラクターしきい値は0.01〜0.99です。', 'WD character threshold must be between 0.01 and 0.99.'))
            self.scan_images()
            self.options = dict(trigger_word=', '.join(triggers), exclude_text=exclude_text, threshold=threshold, character_threshold=character_threshold)
            self.tagger.threshold = threshold
            self.tagger.character_threshold = character_threshold
            pending = [n for n,r in self.records.items() if not r.error]
            captions = self._caption_paths()
            for name in pending:
                rec = self.records[name]
                rec.tags, rec.reviewed, rec.dirty = [], False, False
                rec.caption_digest = caption_digest(self._caption(name, captions))
            failures = [dict(file=n, error=r.error) for n,r in self.records.items() if r.error]
            skipped = 0
            self.job = dict(running=True, request_id=request_id, done=len(failures)+skipped, total=len(self.records), success=0,
                            failed=failures, skipped=skipped, error=None, cancelled=False,
                            phase=ui_text('WD EVA02 Largeを準備中', 'Preparing WD EVA02 Large'),
                            model_seconds=0.0, inference_seconds=0.0)
            self.started_at, self.finished_at = time.monotonic(), None
            self.cancel.clear()
            self.undo_stack.clear()
            self.worker = threading.Thread(target=self._run, args=(pending,triggers,threshold), daemon=True)
            self.worker.start()
            return self.status()

    def _local_image(self, name, directory):
        path = directory / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                staged = Path(scratch) / 'image'
                shutil.copyfile(self._image(name), staged)
                if digest(staged) != self.records[name].fingerprint:
                    raise ValueError(ui_text('画像が変更されました。画像確認からやり直してください。', 'An image changed. Check images again.'))
                staged.replace(path)
        return path

    def _run(self, pending, triggers, threshold):
        staging = None
        try:
            staging = tempfile.TemporaryDirectory(prefix='anima-tagger-inputs-')
            local_dir = Path(staging.name)
            if pending and not self.cancel.is_set():
                load_start = time.monotonic()
                self.tagger.load(cache_dir=self.model_cache)
                with self.lock:
                    self.job['model_seconds'] = round(time.monotonic() - load_start, 2)
            for offset in range(0, len(pending), 4):
                if self.cancel.is_set():
                    break
                names = pending[offset:offset+4]
                with self.lock:
                    self.job['phase'] = ui_text('タグ付け中', 'Tagging')
                inference_start = time.monotonic()
                try:
                    results = self.tagger.predict_batch([self._local_image(n, local_dir) for n in names], threshold)
                    if len(results) != len(names):
                        raise ValueError(ui_text('推論結果の枚数が一致しません。', 'Inference result count does not match.'))
                    outcomes = list(zip(names, results, [None]*len(names)))
                except Exception:
                    outcomes = []
                    for name in names:
                        if self.cancel.is_set():
                            break
                        try:
                            tags = self.tagger.predict_batch([self._local_image(name, local_dir)], threshold)[0]
                            outcomes.append((name,tags,None))
                        except Exception as exc:
                            outcomes.append((name,[],self._error(exc)))
                with self.lock:
                    self.job['inference_seconds'] += round(time.monotonic() - inference_start, 2)
                    for name, tags, error in outcomes:
                        rec = self.records[name]
                        if not error and digest(self._image(name)) != rec.fingerprint:
                            error = ui_text('画像が変更されました。画像確認からやり直してください。', 'An image changed. Check images again.')
                        if error:
                            rec.error = error
                            self.job['failed'].append(dict(file=name,error=error))
                        else:
                            seen = {normalize_tag(n) for n in triggers}
                            out = [TagItem(n, marker='trigger', source='user') for n in triggers]
                            for tag in tags:
                                tag.name = normalize_tag(tag.name)
                                if tag.name and tag.name not in seen:
                                    out.append(tag)
                                    seen.add(tag.name)
                            rec.tags, rec.dirty, rec.reviewed, rec.error = out, True, True, None
                            self.job['success'] += 1
                        self.job['done'] += 1
        except KeyboardInterrupt:
            self.cancel.set()
        except Exception as exc:
            with self.lock:
                if not (isinstance(exc, InterruptedError) and self.cancel.is_set()):
                    self.job['error'] = ui_text('{0}: {1}', '{0}: {1}', type(exc).__name__, ui_pair(self._error(exc)))
        finally:
            if staging is not None:
                try:
                    staging.cleanup()
                except OSError as exc:
                    warnings.warn(ui_text('一時画像の後片付けに失敗しました: {0}', 'Could not clean up temporary images: {0}', type(exc).__name__))
            with self.lock:
                self.job['running'] = False
                self.job['cancelled'] = self.cancel.is_set()
                self.job['phase'] = ui_text('停止', 'Stopped') if self.cancel.is_set() else ui_text('終了', 'Finished')
                self.finished_at = time.monotonic()

    def status(self):
        with self.lock:
            elapsed = (self.finished_at or time.monotonic()) - self.started_at if self.started_at else 0
            providers = [] if self.tagger is None else list(self.tagger.providers)
            return dict(ok=True, **copy.deepcopy(self.job), providers=providers, elapsed_seconds=round(elapsed,1))

    def stop_tagger(self):
        self.cancel.set()
        return self.status()

    def run_tagger(self, *args, **kwargs):
        self.start_tagger(*args, **kwargs)
        self.worker.join()
        return self.status()

    def _thumbnail(self, name):
        path = self._image(name)
        stat = path.stat()
        key = (name, stat.st_size, stat.st_mtime_ns)
        if key not in self.thumbnails:
            result = require_captioner_image(captioner_images([path], 'thumbnail')[0])
            if len(self.thumbnails) >= 30:
                self.thumbnails.pop(next(iter(self.thumbnails)))
            self.thumbnails[key] = 'data:image/jpeg;base64,' + result['data']
        return self.thumbnails[key]

    def duplicate_images(self):
        with self.lock:
            self._idle()
            self._require_project()
            groups, failed = {}, []
            eligible = []
            for name, rec in self.records.items():
                if rec.error:
                    continue
                try:
                    path = self._image(name)
                    if digest(path) != rec.fingerprint:
                        raise ValueError(ui_text('画像が変更されています。画像確認をやり直してください。', 'An image has changed. Check images again.'))
                    eligible.append((name, path))
                except Exception as exc:
                    failed.append(dict(file=name, error=self._error(exc)))
            for (name, path), result in zip(eligible, captioner_images([item[1] for item in eligible], 'digest')):
                try:
                    require_captioner_image(result)
                    key = ((result['width'], result['height']), result['data'])
                    groups.setdefault(key, []).append(name)
                except Exception as exc:
                    failed.append(dict(file=name, error=self._error(exc)))
            duplicates = [names for names in groups.values() if len(names)>1]
            return dict(ok=True, groups=duplicates,
                        previews={names[0]: self._thumbnail(names[0]) for names in duplicates},
                        failed=failed)

    def _load_pending_tags(self, rec, captions=None):
        if rec.reviewed or rec.tags or rec.caption_digest is None:
            return
        raw = read_caption_bytes(self._caption(rec.file, captions))
        if hashlib.sha256(raw).hexdigest() != rec.caption_digest:
            raise ValueError(ui_text('読込中にtxtが変更されました。もう一度読み込んでください。', 'txt changed during reading. Load it again.'))
        triggers = set(parse_triggers(self.options['trigger_word']))
        words = re.split(r'[,\r\n]', clean_tag_text(raw.decode('utf-8-sig')))
        names = dict.fromkeys(caption_tag(word) for word in words)
        rec.tags = [TagItem(name, marker='trigger' if name in triggers else marker_category(name), source='txt')
                    for name in names if name]

    def page(self, page_index=0, tag_filter=''):
        with self.lock:
            self._require_project()
            if type(page_index) is not int or page_index < 0:
                raise ValueError(ui_text('ページ番号が不正です。', 'Invalid page number.'))
            names = sorted(self.records, key=lambda n: (n.casefold(), n))
            if not isinstance(tag_filter, str):
                raise ValueError(ui_text('タグの指定が不正です。', 'Invalid tag selection.'))
            valid = [r for r in self.records.values() if not r.error and r.reviewed]
            counts = Counter(tag for rec in valid for tag in {normalize_tag(t.name) for t in rec.tags if t.name})
            if tag_filter:
                names = [n for n in names if normalize_tag(tag_filter) in {normalize_tag(t.name) for t in self.records[n].tags}]
            index = min(page_index, max(0,(len(names)-1)//PAGE_SIZE))
            self.review_page = index
            start = index * PAGE_SIZE
            items = []
            for name in names[start:start+PAGE_SIZE]:
                rec = self.records[name]
                error, thumb = rec.error, ''
                try:
                    if not error:
                        self._load_pending_tags(rec)
                    thumb = self._thumbnail(name)
                except Exception as exc:
                    error = self._error(exc)
                items.append({**asdict(rec), 'error':error, 'thumbnail':thumb})
            return dict(ok=True, page=index, total=len(names), start=start+1 if names else 0,
                        end=min(start+PAGE_SIZE,len(names)), items=items,
                        selectable_files=[n for n in names if not self.records[n].error],
                        dirty_count=sum(r.dirty for r in self.records.values()), can_undo=bool(self.undo_stack),
                        tag_stats=[dict(tag=tag, count=count, percent=round(100*count/len(valid),1))
                                   for tag,count in counts.most_common(30)], reviewed_count=len(valid))

    def _commit_edit(self, changes):
        before = {n: copy.deepcopy(self.records[n]) for n in changes}
        for name,tags in changes.items():
            rec = self.records[name]
            rec.tags, rec.dirty, rec.reviewed = tags, True, True
        if before:
            self.undo_stack.append(before)
            self.undo_stack = self.undo_stack[-20:]

    def replace_tags(self, file, names):
        with self.lock:
            self._idle()
            self._image(file)
            if file not in self.records or self.records[file].error:
                raise ValueError(ui_text('編集可能な画像を選んでください。', 'Select an editable image.'))
            if not isinstance(names,list) or any(not isinstance(n,str) for n in names):
                raise ValueError(ui_text('タグは文字列の配列で指定してください。', 'Tags must be an array of strings.'))
            old = {t.name:t for t in self.records[file].tags}
            triggers = set(parse_triggers(self.options['trigger_word']))
            out, seen = [], set()
            for raw in names:
                for part in clean_tag_text(raw).split(','):
                    part = caption_tag(part)
                    name = part if part in old or part in triggers else normalize_tag(part)
                    if '\n' in name or '\r' in name:
                        raise ValueError(ui_text('タグ内の改行は使用できません。', 'Line breaks are not allowed inside a tag.'))
                    if name and name not in seen:
                        out.append(old.get(name) or TagItem(name, marker='trigger' if name in triggers else marker_category(name), source='user'))
                        seen.add(name)
            record = self.records[file]
            if not record.reviewed or out != record.tags:
                self._commit_edit({file: out})
            return dict(ok=True, file=file, tags=[asdict(t) for t in out])

    def add_tags(self, file, text):
        with self.lock:
            self._idle()
            self._image(file)
            rec = self.records.get(file)
            if rec is None or rec.error:
                raise ValueError(ui_text('編集可能な画像を選んでください。', 'Select an editable image.'))
            triggers = {normalize_tag(tag): tag for tag in parse_triggers(self.options['trigger_word'])}
            tags = tags_after_addition(rec.tags, parse_tag_additions(text), triggers)
            self._commit_edit({file: tags} if tags != rec.tags else {})
            return dict(ok=True)

    def remove_tags(self, file, remove_text, mode='exact'):
        with self.lock:
            self._idle()
            self._image(file)
            rec = self.records.get(file)
            if rec is None or rec.error:
                raise ValueError(ui_text('編集可能な画像を選んでください。', 'Select an editable image.'))
            if not isinstance(remove_text, str):
                raise ValueError(ui_text('対象の指定が不正です。', 'Invalid target selection.'))
            tags = tags_after_removal(rec.tags, [normalize_tag(remove_text)], mode,
                                      parse_triggers(self.options['trigger_word']))
            removed = len(rec.tags) - len(tags)
            self._commit_edit({file: tags} if tags != rec.tags else {})
            return dict(ok=True, file=file, removed=removed)

    def _batch_targets(self, files, scope):
        if scope not in ('all', 'page', 'selected'):
            raise ValueError(ui_text('対象の指定が不正です。', 'Invalid target selection.'))
        if not isinstance(files, list) or any(not isinstance(name, str) for name in files):
            raise ValueError(ui_text('対象画像が見つかりません。', 'Target image not found.'))
        candidates = self.records if scope == 'all' else dict.fromkeys(files)
        if any(name not in self.records for name in candidates):
            raise ValueError(ui_text('対象画像が見つかりません。', 'Target image not found.'))
        return [name for name in candidates if not self.records[name].error]

    def batch_edit(self, files, add_text='', remove_text='', scope='selected', mode='exact'):
        with self.lock:
            self._idle()
            targets = self._batch_targets(files, scope)
            adds = parse_tag_additions(add_text.replace('\r', ' ').replace('\n', ' '), batch=True)
            remove_tags = parse_tag_text(remove_text.replace('\r', ' ').replace('\n', ' '))
            triggers = {normalize_tag(tag): tag for tag in parse_triggers(self.options['trigger_word'])}
            tags_after_removal([], remove_tags, mode, triggers)
            captions = self._caption_paths()
            changes = {}
            for name in targets:
                rec = self.records[name]
                self._load_pending_tags(rec, captions)
                tags = tags_after_removal(rec.tags, remove_tags, mode, triggers)
                tags = tags_after_addition(tags, adds, triggers)
                if tags != rec.tags:
                    changes[name] = tags
            self._commit_edit(changes)
            return dict(ok=True, targets=len(targets), changed=len(changes),
                        add_text=', '.join((code + ':' if code else '') + name for name, code in adds.values()),
                        remove_text=', '.join(remove_tags))

    def clear_tags(self, files, scope='selected'):
        """Clear reviewed tags in memory; write captions only on explicit save."""
        with self.lock:
            self._idle()
            self._require_project()
            targets = self._batch_targets(files, scope)
            captions = self._caption_paths()
            for name in targets:
                self._load_pending_tags(self.records[name], captions)
            changes = {name: [] for name in targets if self.records[name].tags}
            self._commit_edit(changes)
            return dict(ok=True, targets=len(targets), changed=len(changes))

    def apply_exclusions(self, exclude_text):
        """Remove from existing review results without running the model again."""
        with self.lock:
            self._idle()
            self._require_project()
            removes = set(parse_tag_text(exclude_text))
            if not removes:
                raise ValueError(ui_text('除外するタグを入力してください。', 'Enter tags to exclude.'))
            reviewed = {n:r for n,r in self.records.items() if r.reviewed and not r.error}
            if not reviewed:
                raise ValueError(ui_text('先にタグ付け、または既存txtの画像確認を行ってください。', 'Run tagging or check images with existing txt first.'))
            changes = {}
            removed = 0
            for name, rec in reviewed.items():
                tags = [t for t in rec.tags if t.marker == 'trigger' or normalize_tag(t.name) not in removes]
                if len(tags) != len(rec.tags):
                    changes[name] = tags
                    removed += len(rec.tags) - len(tags)
            old = self.options['exclude_text']
            self.options['exclude_text'] = exclude_text
            try:
                self._commit_edit(changes)
            except Exception:
                self.options['exclude_text'] = old
                raise
            return dict(ok=True, changed=len(changes), removed=removed)

    def undo(self):
        with self.lock:
            self._idle()
            if not self.undo_stack:
                return dict(ok=True, changed=0)
            before = self.undo_stack[-1]
            self.records.update(copy.deepcopy(before))
            self.undo_stack.pop()
            return dict(ok=True, changed=len(before))

    def write_captions(self, overwrite=False):
        return self._write_captions(overwrite=overwrite)

    def create_missing_captions(self):
        """Create matching TXT files only where none exist, including saved reviews."""
        return self._write_captions(missing_only=True)

    def _write_captions(self, overwrite=False, missing_only=False):
        with self.lock:
            self._idle()
            if type(overwrite) is not bool:
                raise ValueError(ui_text('上書きはチェックで指定してください。', 'Use a boolean value for overwrite.'))
            self._require_project()
            written, skipped, failed = [], [], []
            saved_images = set()
            counts = Counter(p.stem.casefold() for p in self.list_image_paths())
            captions = self._caption_paths()
            for name,rec in sorted(self.records.items()):
                if rec.error or not rec.reviewed:
                    skipped.append(dict(file=name, reason=rec.error or ui_text('未タグ付け', 'Not tagged')))
                    continue
                if not missing_only and not rec.dirty:
                    continue
                try:
                    image, txt = self._image(name), self._caption(name, captions)
                    if missing_only and txt.exists():
                        skipped.append(dict(file=name, reason=ui_text('既存txtを保持', 'Existing txt preserved')))
                        continue
                    if counts[image.stem.casefold()] != 1 or digest(image) != rec.fingerprint:
                        raise ValueError(ui_text('画像の変更・削除・同名衝突があります。画像確認をやり直してください。', 'Images changed, were deleted or have conflicting filenames. Check images again.'))
                    original = read_caption_bytes(txt) if txt.exists() else None
                    current = hashlib.sha256(original).hexdigest() if original is not None else None
                    if not missing_only and current != rec.caption_digest:
                        raise ValueError(ui_text('txtが外部で変更されています。既存内容を保護するため保存を停止しました。', 'txt was changed externally. Saving stopped to protect existing content.'))
                    if txt.exists() and not overwrite:
                        skipped.append(dict(file=name,reason=ui_text('上書きオフ', 'Overwrite disabled')))
                        continue
                    content = ', '.join(dict.fromkeys(t.name for t in rec.tags if t.name)).encode('utf-8')
                    check_caption_size(len(content))
                    if txt.exists():
                        backup = self._inside(self.cache_dir / 'backups' / current / txt.name, self.cache_dir)
                        if not backup.exists():
                            atomic_write(backup, original)
                        atomic_write(txt, content)
                    else:
                        create_caption(txt, content)
                    rec.caption_digest, rec.dirty = hashlib.sha256(content).hexdigest(), False
                    written.append(txt.name)
                    saved_images.add(name)
                except Exception as exc:
                    failed.append(dict(file=name,error=self._error(exc)))
            if written:
                for before in self.undo_stack:
                    for name in saved_images.intersection(before):
                        del before[name]
                self.undo_stack = [before for before in self.undo_stack if before]
            return dict(ok=True, written=len(written), files=written, skipped=skipped, failed=failed,
                        dataset_dir=str(self.dataset_dir))


def select_captioner_session(root, previous, show=None):
    path = Path(root).expanduser()
    with previous.lock if previous is not None else nullcontext():
        outdated = previous is not None and not isinstance(previous, AnimaTaggerApp)
        if previous is None or not path.is_absolute():
            app = AnimaTaggerApp(root)
        else:
            app = previous
            if outdated or path.resolve() != previous.root:
                previous._idle()
                prompt = ui_text('未保存のタグがあります。編集を破棄して続けますか？', 'Discard unsaved tags and continue?')
                if not previous.unsaved_edits()['pending'] or input(str(prompt) + ' [y/N] ').strip().lower() == 'y':
                    tagger = previous.tagger if not outdated and isinstance(previous.tagger, WDEVA02Large) else None
                    app = AnimaTaggerApp(root, tagger=tagger)
        switching = previous is not None and app is not previous
        with app.lock:
            try:
                if show is not None:
                    show(app)
            except BaseException:
                if switching:
                    app.tagger = None
                raise
            if switching or outdated:
                previous.tagger = None
            if outdated and app is previous:
                print(ui_text('①「準備」の前に開いた画面です。タグを保存してから②を再実行してください。',
                              'This screen was opened before ① Prepare was run again. Save your tags, then run ② again.'))
        return app


def captioner_view_state(app):
    with app.lock:
        if not app.project_name:
            return None
        return dict(project=app.project_name, dataset=str(app.dataset_dir), options=dict(app.options),
                    legacy_layout=app.project_path.parent == app.root or app.project_path.parent.name == 'training',
                    page=getattr(app, 'review_page', 0),
                    review=any(rec.reviewed for rec in app.records.values()),
                    existing_txt=sum(r.caption_digest is not None for r in app.records.values()))


def register_colab_callbacks(app, prefix):
    from google.colab import output
    from IPython.display import JSON
    methods = {'mount_drive':app.mount_drive, 'create_project':app.create_project,
               'load_display_settings':app.load_display_settings, 'apply_display_settings':app.apply_display_settings,
               'unsaved_edits':app.unsaved_edits,
               'open_project':app.set_existing_project, 'scan_images':app.scan_images,
               'start_tagger':app.start_tagger, 'status':app.status, 'stop_tagger':app.stop_tagger,
               'set_language':ui_set_language,
               'page':app.page, 'replace_tags':app.replace_tags, 'add_tags':app.add_tags,
               'remove_tags':app.remove_tags, 'batch_edit':app.batch_edit,
               'clear_tags':app.clear_tags,
               'undo':app.undo, 'write_captions':app.write_captions, 'apply_exclusions':app.apply_exclusions,
               'create_missing_captions':app.create_missing_captions,
               'load_existing_captions':app.load_existing_captions,
               'duplicate_images':app.duplicate_images}
    def wrap(fn):
        def callback(*args):
            try:
                return JSON(ui_response(fn(*args)))
            except Exception as exc:
                error = ui_pair(app._error(exc))
                return JSON(ui_response(dict(ok=False, error=ui_text('{0}: {1}', '{0}: {1}', type(exc).__name__, error))))
        return callback
    for name, fn in methods.items():
        output.register_callback(f'{prefix}.{name}', wrap(fn))
    return [f'{prefix}.{name}' for name in methods]
