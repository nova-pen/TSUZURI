# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Build dark settings and plain training output in a cancellable Colab cell."""
import json
import re
from pathlib import Path
from build_notebook import build_notebook, form, markdown

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[1]/'Anima_LoRA_Trainer.ipynb'


def ui_html():
    html=(HERE/'dark_ui.html').read_text(encoding='utf-8')
    options = []
    for size in range(512, 1537, 64):
        selected = ' selected' if size == 1024 else ''
        options.append(f'<option value="{size}"{selected}>{size}px</option>')
    html = html.replace('/*RESOLUTIONS*/', ''.join(options))
    names=('constant','cosine','cosine_with_restarts','constant_with_warmup','linear','polynomial')
    return html.replace('/*SCHEDULERS*/',''.join('<option'+(' selected' if n=='constant' else '')+'>'+n+'</option>' for n in names))


def preview_html():
    preview=ui_html().replace('<script>/*JS*/</script>','').replace('<button','<button disabled').replace('<input','<input disabled').replace('<select','<select disabled')
    return preview.replace('<header>','<header><p>画面プレビュー / Preview：⓪ → ①を実行すると入力・操作できます。 / Run ⓪ → ① to use these controls.</p>')


def build_dark_notebook():
    original=build_notebook()
    adapter=re.sub(r'^from ui_i18n import .*\n', '', (HERE/'dark_ui.py').read_text(encoding='utf-8'), flags=re.M)
    source='''#@title ① 設定 / Settings
#@markdown 設定画面を開く（Open settings）
if 'ui_text' not in globals():
    raise ValueError('先に⓪を実行してください。 / Run ⓪ first.')
if not globals().get('drive_ready', False):
    raise ValueError(ui_text('先に⓪を実行してください。', 'Run ⓪ first.'))
if getattr(globals().get('anima_session'), 'running', False):
    raise RuntimeError(ui_text('学習中は画面を再起動できません。', 'The settings screen cannot be restarted during training.'))
prepare_image_environment()
'''+adapter+'\nDARK_HTML = '+repr(ui_html())+'\nDARK_JS = '+repr((HERE.parent/'ui_i18n.js').read_text(encoding='utf-8')+'\n'+(HERE/'dark_ui.js').read_text(encoding='utf-8'))+'''
from IPython.display import HTML, display
prefix = 'anima_trainer_' + uuid4().hex
register_trainer_ui(globals(), prefix)
display(HTML(DARK_HTML.replace('/*JS*/', 'const CONFIG = '+json.dumps(dict(prefix=prefix, **ui_config())).replace('<', '\\\\u003c')+';\\n'+DARK_JS)))
'''
    dashboard=form('anima-dark-ui',source)
    original['cells']=[markdown('anima-header','''# Anima LoRA Trainer
**TSUZURI** — Anima LoRA Trainer for Colab

ランタイムで **GPU** を選び、**⓪ → ① → ②** の順に実行します。設定はDriveに自動保存し、次回復元します。

Select a **GPU** runtime and run **⓪ → ① → ②** in order. Settings are saved to your Drive and restored next time.
'''),original['cells'][1],dashboard,form('anima-dark-start','''#@title ② 学習開始 / Start training
#@markdown ①で「反映済み」を確認して実行。停止は ■（Run after Applied in ①. Stop with ■）
if 'ui_text' not in globals():
    raise ValueError('先に⓪と①を実行してください。 / Run ⓪ and ① first.')
if globals().get('_trainer_ui_dirty', True):
    print(ui_text('学習はまだ開始していません。①の画面で「設定を反映」を押し、「反映済み」を確認してから②を再実行してください。', 'Training has not started. Click Apply settings in ①, confirm Applied, then run ② again.'))
    print(ui_text('Driveからの設定復元・自動保存だけでは、学習への反映は完了しません。入力変更や①の再実行後も、もう一度反映してください。', 'Restoring or saving settings does not apply them to training. Apply again after editing inputs or rerunning ①.'))
else:
    _results = start_notebook_training(globals())
''')]
    original['metadata']['colab']['private_outputs']=True
    return original


if __name__=='__main__':
    notebook=build_dark_notebook()
    TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(TARGET.name)
