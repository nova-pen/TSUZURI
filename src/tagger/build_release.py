# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Build a self-contained .py without requiring neighboring UI assets at runtime."""
from pathlib import Path
import json
import re

BASE = Path(__file__).resolve().parent
TARGET = BASE.parents[1] / 'Anima_Captioner.py'


def build():
    model = (BASE/'model.py').read_text(encoding='utf-8').replace('from __future__ import annotations\n','')
    dictionary = json.loads((BASE/'captioner_tag_dictionary.json').read_text(encoding='utf-8'))
    dictionary_source = '_TAG_DICTIONARY_JSON = Path(__file__).with_name("captioner_tag_dictionary.json").read_text(encoding="utf-8")'
    if model.count(dictionary_source) != 1:
        raise ValueError('Could not locate the bundled tag dictionary assignment.')
    model = model.replace(dictionary_source, '_TAG_DICTIONARY_JSON = ' + repr(
        json.dumps(dictionary, ensure_ascii=False, separators=(',', ':'))), 1)
    app = (BASE/'anima_tagger.py').read_text(encoding='utf-8').replace('from __future__ import annotations\n','')
    app = app.replace('from project_layout import training_folder', (BASE.parent/'project_layout.py').read_text(encoding='utf-8'))
    common = (BASE.parent/'ui_translations.py').read_text(encoding='utf-8') + '\n' + (BASE.parent/'ui_i18n.py').read_text(encoding='utf-8').replace('from ui_translations import UI_LANGUAGES, UI_TRANSLATIONS\n', '')
    worker = (BASE/'image_worker.py').read_text(encoding='utf-8')
    model = re.sub(r'^from ui_i18n import .*\n', '', model, flags=re.M)
    app = re.sub(r'^from ui_i18n import .*\n', '', app, flags=re.M)
    model = re.sub(r'^from image_worker import .*\n', '', model, flags=re.M)
    app = re.sub(r'^from image_worker import .*\n', '', app, flags=re.M)
    start = app.index('from model import (')
    end = app.index('safe_project_name)',start) + len('safe_project_name)')
    app = app[:start]+app[end:]
    html = (BASE/'ui.html').read_text(encoding='utf-8').replace('/*__CSS__*/',(BASE/'style.css').read_text(encoding='utf-8'))
    js = (BASE.parent/'ui_i18n.js').read_text(encoding='utf-8')+'\n'+(BASE/'app.js').read_text(encoding='utf-8')
    launcher = '''
def launch(root='/content/drive/MyDrive/loras_storage', previous=None):
    return select_captioner_session(root, previous, _show_captioner)

def _show_captioner(app):
    from IPython.display import HTML, display
    from uuid import uuid4
    app.mount_drive()
    prefix = 'anima_tagger_' + uuid4().hex
    register_colab_callbacks(app, prefix)
    config = json.dumps(dict(prefix=prefix, root=str(app.root), session=captioner_view_state(app), **ui_config()), ensure_ascii=False).replace('<', '\\\\u003c')
    html = UI_HTML.replace('/*__JS__*/', 'const CONFIG = ' + config + ';\\n' + UI_JS)
    display(HTML(html))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Anima Captioner / Google Colab')
    parser.add_argument('--root', default=str(DEFAULT_ROOT), help='学習側と共通のloras_storageパス / Shared loras_storage path used by Trainer')
    args = parser.parse_args()
    APP = launch(args.root)
'''
    return '# SPDX-License-Identifier: GPL-3.0-only\n# Copyright (C) 2026 Novapen\n# Anima Captioner — generated from src/tagger/ sources\nfrom __future__ import annotations\n'+common+'\n'+worker+'\n'+model+'\n'+app+'\nUI_HTML = '+repr(html)+'\nUI_JS = '+repr(js)+'\n'+launcher


if __name__ == '__main__':
    TARGET.write_text(build(),encoding='utf-8')
    print(TARGET.name)
