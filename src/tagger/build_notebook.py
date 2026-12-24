# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Package the compact controls and backend into a standalone Colab notebook."""
import json
import ast
import hashlib
import re
from textwrap import indent
from pathlib import Path
from build_release import build

BASE = Path(__file__).resolve().parent
TARGET = BASE.parents[1] / 'Anima_Captioner.ipynb'


def cell(kind, source, ident):
    result = dict(id=ident, cell_type=kind, metadata={'id': ident}, source=source.splitlines(True))
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
        result['metadata']['cellView'] = 'form'
    return result


def preview_html():
    html = (BASE/'ui.html').read_text(encoding='utf-8')
    html = html.replace('/*__CSS__*/', (BASE/'style.css').read_text(encoding='utf-8'))
    html = html.replace('<script>/*__JS__*/</script>', '')
    html = re.sub(r'<(button|input|textarea|select)\b', r'<\1 disabled', html)
    html = html.replace('<body>', '<body><div class="preview-banner">画面プレビュー / Preview — ⓪ → ① → ②を実行すると、この画面で操作できます。 / Run ⓪ → ① → ② to use these controls.</div>')
    html = html.replace('<div class="cards" id="cards"></div>', '<div class="cards" id="cards"><div class="empty-review">タグ付けが終わると、ここに5枚ずつ画像とタグが表示されます。 / Images and tags appear here, five at a time, after tagging.</div></div>')
    return html


def setup_helpers(packages):
    # Reuse the backend's masking without importing its not-yet-installed deps.
    source = (BASE/'anima_tagger.py').read_text(encoding='utf-8')
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == 'redact_error_text')
    redactor = ast.get_source_segment(source, node).replace(
        'def redact_error_text(', 'def _redact_setup_log(', 1)
    command = ['install', '-q', '--progress-bar', 'off',
               '--index-url', 'https://pypi.org/simple',
               *[package for package in packages if not package.lower().startswith('pillow==')]]
    pillow_version = next((package.split('==', 1)[1] for package in packages
                           if package.lower().startswith('pillow==')), None)
    worker = (BASE/'image_worker.py').read_text(encoding='utf-8')
    if pillow_version is not None and f"CAPTIONER_PILLOW_VERSION = {pillow_version!r}" not in worker:
        raise ValueError('Pillow pins in requirements and image worker differ.')
    return '''import re, subprocess, sys, tempfile, traceback
from html import escape as _setup_escape
from IPython.display import HTML as _SetupHTML, display as _setup_display
''' + (BASE.parent/'ui_translations.py').read_text(encoding='utf-8') + '\n' + (BASE.parent/'ui_i18n.py').read_text(encoding='utf-8').replace('from ui_translations import UI_LANGUAGES, UI_TRANSLATIONS\n', '') + '\n' + worker + '\n' + redactor + '''

def _show_setup_log(text, *, failed=False):
    if not failed and not text.strip():
        return
    private_paths = (globals().get('loras_storage'),
                     getattr(globals().get('APP'), 'root', None))
    text = _redact_setup_log(text, private_paths)
    print()
    _setup_display(_SetupHTML(('<details open>' if failed else '<details>') + '<summary>'+_setup_escape(ui_text('エラーログ', 'Setup logs'))+'</summary>'
        '<pre style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:360px;overflow:auto">'
        + _setup_escape(text[-32768:]) + '</pre></details>'))

def _prepare_tagger_environment():
    print(ui_text('実行環境を準備しています…', 'Preparing the environment…'))
    if sys.version_info[:2] < (3, 11):
        return False, ui_text('画像処理にはPython 3.11以上が必要です。現在のColabランタイムを使用してください。', 'Image processing requires Python 3.11 or later. Use a current Colab runtime.')
    failed, reason = False, ''
    with tempfile.TemporaryFile(mode='w+b') as log:
        try:
            def run(command, timeout):
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=timeout, check=False)
                if result.returncode != 0:
                    raise RuntimeError(ui_text(f'準備が終了コード {result.returncode} で失敗しました。', f'Setup failed with exit code {result.returncode}.'))
            prepare_captioner_image_environment(run)
            run([sys.executable, '-m', 'pip', *''' + repr(command) + '''], 1200)
        except KeyboardInterrupt:
            failed, reason = True, ui_text('準備を停止しました。', 'Setup stopped.')
        except subprocess.TimeoutExpired:
            failed, reason = True, ui_text('準備がタイムアウトしました。①を再実行してください。', 'Setup timed out. Run ① again.')
        except Exception as exc:
            failed, reason = True, f'{type(exc).__name__}: {exc}'
        log.seek(0, 2)
        omitted = log.tell() > 32768
        log.seek(max(0, log.tell() - 32768))
        text = log.read().decode('utf-8', errors='replace')
        if omitted:
            # Do not display a partial first record that lost its token/key prefix.
            records = re.split(r'[\\r\\n]', text, maxsplit=1)
            text = 'ログの末尾を表示します。 / Showing the log tail.\\n' + (records[1] if len(records) > 1 else '[長すぎるログ行を省略 / oversized log line omitted]')
    private_paths = (globals().get('loras_storage'),
                     getattr(globals().get('APP'), 'root', None))
    return not failed, _redact_setup_log(text + ('\\n' + reason if reason else ''), private_paths)
'''


def build_notebook():
    implementation = build().split("\nif __name__ == '__main__':", 1)[0].replace('from __future__ import annotations\n', '')
    # Setup already defines the image worker before installing kernel dependencies.
    implementation = implementation.replace((BASE/'image_worker.py').read_text(encoding='utf-8'), '', 1)
    packages = [line.strip() for line in (BASE/'requirements.txt').read_text(encoding='utf-8').splitlines()
                if line.strip() and not line.lstrip().startswith('#')]
    helpers = setup_helpers(packages)
    build_id = hashlib.sha256((implementation + '\n' + helpers).encode('utf-8')).hexdigest()
    setup = '''#@title ① 準備 / Prepare
#@markdown 必要なライブラリを準備（Install required libraries）
from __future__ import annotations
if 'APP' in globals() and APP.job.get('running'):
    raise RuntimeError('タグ付けが完了してから、このセルを再実行してください。 / Wait for tagging to finish before running this cell again.')
globals().pop('_ANIMA_TAGGER_BUILD', None)
'''+helpers+'''
_setup_ready, _setup_log = False, ''
try:
    _setup_ready, _setup_log = _prepare_tagger_environment()
    if _setup_ready:
'''+indent(implementation, '        ')+'''
except KeyboardInterrupt:
    _setup_ready = False
    _setup_log += '\\n' + ui_text('準備を停止しました。', 'Setup stopped.')
except Exception:
    _setup_ready = False
    _setup_log += '\\n' + traceback.format_exc()
if _setup_ready:
    _ANIMA_TAGGER_BUILD = '''+repr(build_id)+'''
    print(ui_text('準備ができました。②を実行すると操作画面が開きます。', 'Ready. Run ② to open the controls.'))
else:
    print(ui_text('準備できませんでした。▶ エラーログを確認して、①を再実行してください。', 'Setup failed. Check Setup logs, then run ① again.'))
_show_setup_log(_setup_log, failed=not _setup_ready)
'''
    launcher = '''#@title ② 起動 / Launch
#@markdown 操作画面を開く。共通の保存先はTrainerと同じ `loras_storage`（Open the controls. Use the same `loras_storage` folder as Trainer.）
loras_storage = "/content/drive/MyDrive/loras_storage" #@param {type:"string"}
if 'ui_text' not in globals():
    raise RuntimeError('先に①「準備」を実行してください。 / Run ① Prepare first.')
if 'AnimaTaggerApp' not in globals() or globals().get('_ANIMA_TAGGER_BUILD') != __EXPECTED_BUILD__:
    raise RuntimeError(ui_text('このNotebookの①「準備」を実行してから、②を実行してください。古い画面のコードが残っている可能性があります。', 'Run ① Prepare in this notebook before ②. Older UI code may still be loaded.'))
if 'APP' in globals() and APP.job.get('running'):
    raise RuntimeError(ui_text('タグ付けが完了してから、このセルを再実行してください。', 'Wait for tagging to finish before running this cell again.'))
APP = launch(loras_storage, previous=globals().get('APP'))
'''
    ui_cell = cell('code', launcher.replace('__EXPECTED_BUILD__', repr(build_id)), 'open-tagger')
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'colab': {'name': 'Anima_Captioner.ipynb', 'provenance': [], 'private_outputs': True},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'}, 'accelerator': 'GPU',
    }, cells=[
        cell('markdown', '''# Anima Captioner
**TSUZURI** — Anima Captioner for Colab

ランタイムで **GPU** を選び、**⓪ → ① → ②** の順に実行します。タグはtxtへ保存するまで残りません。

Select a **GPU** runtime and run **⓪ → ① → ②** in order. Tags are kept only after you save them to txt.
''', 'introduction'),
        cell('code', '''#@title ⓪ Drive接続 / Connect Drive
#@markdown Driveへの接続を許可（Allow Drive access）
from google.colab import drive
drive.mount('/content/drive')
''', 'connect-drive'),
        cell('code', setup, 'install-dependencies'), ui_cell,
    ])


if __name__ == '__main__':
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(TARGET.name)
