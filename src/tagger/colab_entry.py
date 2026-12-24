# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Colab entry point; resources resolve relative to this file, not the current directory."""
from pathlib import Path
from uuid import uuid4
from IPython.display import HTML, display
from anima_tagger import select_captioner_session, captioner_view_state, register_colab_callbacks, ui_config
import json


def launch(root='/content/drive/MyDrive/loras_storage', previous=None):
    return select_captioner_session(root, previous, _show_captioner)


def _show_captioner(app):
    # Mount from the cell so Colab can present its normal authorization prompt.
    app.mount_drive()
    prefix = 'anima_tagger_' + uuid4().hex
    register_colab_callbacks(app, prefix)
    base = Path(__file__).resolve().parent
    html = (base / 'ui.html').read_text(encoding='utf-8')
    js = (base.parent/'ui_i18n.js').read_text(encoding='utf-8') + '\n' + (base / 'app.js').read_text(encoding='utf-8')
    config = json.dumps(dict(prefix=prefix, root=str(app.root), session=captioner_view_state(app), **ui_config()), ensure_ascii=False).replace('<','\\u003c')
    html = html.replace('/*__CSS__*/', (base / 'style.css').read_text(encoding='utf-8'))
    html = html.replace('/*__JS__*/', 'const CONFIG = ' + config + ';\n' + js)
    display(HTML(html))


if __name__ == '__main__':
    APP = launch()
