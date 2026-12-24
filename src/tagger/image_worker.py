# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
"""Decode images in an owned environment without replacing Colab packages."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

CAPTIONER_PILLOW_VERSION = '13.0.0'
CAPTIONER_IMAGE_ENV = Path('/content') / f'anima-captioner-images-py{sys.version_info.major}{sys.version_info.minor}-pillow130'

CAPTIONER_IMAGE_SCRIPT = '''import base64, hashlib, io, json, sys
from pathlib import Path
import PIL
if sys.prefix == sys.base_prefix or PIL.__version__ != sys.argv[3]:
    raise RuntimeError('The isolated Pillow version does not match the required version')
from PIL import Image, ImageOps
request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
results = []
for index, path in enumerate(request['paths']):
    try:
        with Image.open(path, formats=('PNG', 'JPEG', 'WEBP')) as original:
            image = ImageOps.exif_transpose(original)
            image.load()
            action, size = request['action'], request['size']
            data = ''
            if action == 'thumbnail':
                image = image.convert('RGB')
                image.thumbnail((720, 720))
                output = io.BytesIO()
                image.save(output, 'JPEG', quality=85)
                data = base64.b64encode(output.getvalue()).decode('ascii')
            elif action == 'digest':
                image = image.convert('RGBA')
                data = hashlib.sha256(image.tobytes()).hexdigest()
            elif action == 'wd':
                image = image.convert('RGBA')
                background = Image.new('RGBA', image.size, (255, 255, 255, 255))
                image = Image.alpha_composite(background, image).convert('RGB')
                side = max(image.size)
                # Bound square padding even for very narrow, tall images.
                if side > 4096:
                    image = image.resize((max(1, image.width * 4096 // side),
                                          max(1, image.height * 4096 // side)), Image.Resampling.BICUBIC)
                    side = max(image.size)
                canvas = Image.new('RGB', (side, side), 'white')
                canvas.paste(image, ((side-image.width)//2, (side-image.height)//2))
                image = canvas.resize((size, size), Image.Resampling.BICUBIC)
            if action == 'wd':
                (Path(sys.argv[2]).parent / f'pixels-{index}.rgb').write_bytes(image.tobytes())
            results.append(dict(width=image.width, height=image.height, data=data, error=''))
    except Exception as exc:
        results.append(dict(width=0, height=0, data='', error=type(exc).__name__))
Path(sys.argv[2]).write_text(json.dumps(results), encoding='utf-8')
'''


def captioner_image_python():
    return CAPTIONER_IMAGE_ENV / 'bin' / 'python'


def prepare_captioner_image_environment(run):
    """The supplied runner captures setup output and raises on failure."""
    target = captioner_image_python()
    config = CAPTIONER_IMAGE_ENV / 'pyvenv.cfg'
    if (CAPTIONER_IMAGE_ENV.is_symlink() or config.is_symlink()
            or (CAPTIONER_IMAGE_ENV.exists() and not CAPTIONER_IMAGE_ENV.is_dir())):
        raise RuntimeError('Image environment is not a regular isolated folder.')
    if config.is_file() and not re.search(r'(?mi)^include-system-site-packages\s*=\s*false\s*$', config.read_text(encoding='utf-8')):
        raise RuntimeError('Image environment must not share Colab packages.')
    if not target.is_file() or not config.is_file():
        run([sys.executable, '-I', '-m', 'venv', '--without-pip', str(CAPTIONER_IMAGE_ENV)], 180)
    run([sys.executable, '-I', '-m', 'pip', '--isolated', '--python', str(target),
         'install', '-q', '--progress-bar', 'off', '--no-deps', '--only-binary=:all:',
         '--index-url', 'https://pypi.org/simple', 'Pillow==' + CAPTIONER_PILLOW_VERSION], 600)
    run([str(target), '-I', '-B', '-c',
         "import sys, PIL\nif sys.prefix == sys.base_prefix or PIL.__version__ != sys.argv[1]:\n    raise RuntimeError('The isolated Pillow version does not match the required version')",
         CAPTIONER_PILLOW_VERSION], 60)


def captioner_images(paths, action='inspect', *, size=448):
    """Return bounded metadata or processed pixels; never import kernel Pillow."""
    if action not in ('inspect', 'thumbnail', 'digest', 'wd') or type(size) is not int or not 1 <= size <= 4096:
        raise ValueError('Invalid image operation.')
    if not paths:
        return []
    parent = (Path('/content') if Path('/content').is_dir() else Path(tempfile.gettempdir())).resolve()
    if parent.is_relative_to(Path('/content/drive').resolve()) or any(
            parent.is_relative_to(Path(path).resolve().parent) for path in paths):
        raise ValueError('Image temporary files must be outside Drive and dataset.')
    with tempfile.TemporaryDirectory(prefix='anima-captioner-images-', dir=parent) as scratch:
        request, output = Path(scratch) / 'request.json', Path(scratch) / 'result.json'
        request.write_text(json.dumps(dict(paths=[str(path) for path in paths], action=action, size=size)), encoding='utf-8')
        with tempfile.TemporaryFile() as log:
            result = subprocess.run([str(captioner_image_python()), '-I', '-B', '-c', CAPTIONER_IMAGE_SCRIPT,
                                     str(request), str(output), CAPTIONER_PILLOW_VERSION],
                                    stdout=log, stderr=subprocess.STDOUT, timeout=max(120, len(paths)*10), check=False)
        if result.returncode != 0:
            raise RuntimeError('Image processing failed. Run ① Prepare again.')
        limit = 1024 + len(paths) * (720*720*4 if action == 'thumbnail' else 256)
        with output.open('rb') as handle:
            raw = handle.read(limit + 1)
        if len(raw) > limit:
            raise ValueError('Image results exceed the expected size.')
        records = json.loads(raw)
        if not (isinstance(records, list) and len(records) == len(paths) and all(
                isinstance(item, dict) and set(item) == {'width', 'height', 'data', 'error'}
                and type(item['width']) is int and type(item['height']) is int
                and item['width'] >= 0 and item['height'] >= 0
                and isinstance(item['data'], str) and isinstance(item['error'], str) and len(item['error']) <= 80
                and (item['error'] or (item['width'] > 0 and item['height'] > 0)) for item in records)):
            raise ValueError('Invalid image processing results.')
        for item in records:
            if not item['error']:
                if action == 'thumbnail' and (max(item['width'], item['height']) > 720 or not re.fullmatch(r'[A-Za-z0-9+/]+={0,2}', item['data'])):
                    raise ValueError('Invalid thumbnail result.')
                if action == 'digest' and not re.fullmatch(r'[a-f0-9]{64}', item['data']):
                    raise ValueError('Invalid image digest result.')
        if action == 'wd':
            for index, item in enumerate(records):
                if not item['error']:
                    with (Path(scratch) / f'pixels-{index}.rgb').open('rb') as handle:
                        item['pixels'] = handle.read(size*size*3 + 1)
                    if (item['width'], item['height']) != (size, size) or len(item['pixels']) != size*size*3:
                        raise ValueError('Invalid processed image dimensions.')
        return records


def require_captioner_image(record):
    if record['error']:
        raise ValueError('Could not read image (' + record['error'] + ').')
    return record
