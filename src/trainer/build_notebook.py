# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Build a standalone notebook with native, sequential Colab forms."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[1] / "Anima_LoRA_Trainer.ipynb"


def form(cell_id, source):
    return {"cell_type": "code", "id": cell_id, "metadata": {"id": cell_id, "cellView": "form"},
            "execution_count": None, "outputs": [], "source": source.strip().splitlines(keepends=True)}


def markdown(cell_id, source):
    return {"cell_type": "markdown", "id": cell_id, "metadata": {"id": cell_id},
            "source": source.strip().splitlines(keepends=True)}


def build_notebook():
    backend = (HERE / "trainer.py").read_text(encoding="utf-8")
    backend = backend.replace('from project_layout import training_folder', (HERE.parent/'project_layout.py').read_text(encoding='utf-8'))
    backend = (HERE.parent/'ui_translations.py').read_text(encoding='utf-8') + '\n' + (HERE.parent/'ui_i18n.py').read_text(encoding='utf-8').replace('from ui_translations import UI_LANGUAGES, UI_TRANSLATIONS\n', '') + '\n' + re.sub(r'^from ui_i18n import .*\n', '', backend, flags=re.M)
    header = '''# Anima LoRA Trainer

Colabの「ランタイムのタイプを変更」で **GPU** を選び、下の **▶** を上から順に押します。

**⓪ Drive接続 → ① LoRAと保存先 → ② モデル → ③ 学習設定 → ④ 学習開始**

⓪〜③（LoRA欄を含む）を実行して準備を済ませ、最後に **④の▶を1回** 押すと学習を開始します。
'''
    drive = '''#@title ⓪ Drive接続 / Connect Drive
#@markdown Driveへの接続を許可（Allow Drive access）
'''
    drive += "\n" + backend + '''

# Define helpers and connect Drive; no dependency installation or training here.
drive_ready = False
mount_drive()
drive_ready = True
print(ui_text("Google Driveに接続しました。①へ進んでください。", "Google Drive connected. Continue to ①."))
'''
    prepare = '''#@title ## ① LoRAと保存先
#@markdown **LoRA名** — ファイル名とプロジェクトフォルダー名になります。
project_name = "" #@param {type:"string"}
#@markdown **トリガーワード:** — 1語なら「A」、複数なら「A, B」みたいに半角カンマ＋スペース（`, `）で区切ります。
trigger_word = "" #@param {type:"string"}
#@markdown 入力した語をすべて学習用キャプションの先頭に追加します。元のキャプションは変更しません。
#@markdown **LoRAの保存先** — このフォルダー内の `training / LoRA名 / dataset` を参照します。モデルは共通の `CLIP / Checkpoint / VAE` に保存します。
loras_storage_path = "/content/drive/MyDrive/loras_storage" #@param {type:"string"}
#@markdown **フォルダーを作成する** — オフ：既存のdatasetを参照。オン：`LoRA名 / dataset・output・logs` を作成して、そのdatasetを参照します。
create_folders = False #@param {type:"boolean"}
#@markdown 新規作成後は、表示された `dataset` に画像と同名の `.txt` を入れます（例：`001.png` と `001.txt`）。既存ファイルはそのまま残ります。
#@markdown ①を再実行したら、②と③も再実行してください。

if not globals().get("drive_ready", False):
    raise ValueError("先に「⓪ Google Driveに接続 / Connect Google Drive」の▶を押してください。")
anima_session = None
_prepared_session = ColabSession(
    project_name, storage_root=loras_storage_path.strip() or STORAGE_ROOT,
    trigger_word=trigger_word.strip(),
)
_prepared_paths = prepare_project(_prepared_session.settings(), _prepared_session.storage_root, create_folders=create_folders)
anima_session = _prepared_session
show_paths(_prepared_paths)
'''
    models = '''#@title ## ② モデル
#@markdown **毎回、使用するモデルのパスを指定してください。** ファイル、または保存フォルダーを指定できます。
#@markdown **Checkpoint** — Anima本体の非量子化 `.safetensors`。他の作者によるAnima互換モデルも指定できます。学習時はDiTとして使用します。
Checkpoint = "" #@param {type:"string"}
#@markdown **CLIP** — `.safetensors`、その保存フォルダー、またはHugging Face形式のモデルフォルダー。
qwen3_path = "" #@param {type:"string"}
#@markdown **VAE** — Qwen-Image VAEのファイル、または保存フォルダー。
vae_path = "" #@param {type:"string"}
#@markdown **持ち込み**：DriveやColabのファイル欄にモデルを置き、そのパスを入力します。フォルダー内に候補が複数ある場合はファイルを指定してください。
#@markdown **空欄のモデルだけ** [Anima公式](https://huggingface.co/circlestone-labs/Anima) から取得します。他のフォルダーは自動検索しません。入力したパスが見つからない場合は、修正を求めて停止します。
#@markdown 公式モデルは①の保存先にある `Checkpoint / CLIP / VAE` に保存し、取得済みなら再利用します。

_session = current_session(globals())
_session.apply_models(dit_path=Checkpoint.strip(), qwen3_path=qwen3_path.strip(), vae_path=vae_path.strip())
show_models(_session)
'''
    basic = '''#@title ## ③ 学習設定 { run: "auto", vertical-output: true }
#@markdown ### 画像・タグ
#@markdown **画像サイズ** — 初期値は1024pxです。縦横比は画像に合わせて処理します。
image_size = "1024" #@param ["512", "576", "640", "704", "768", "832", "896", "960", "1024", "1088", "1152", "1216", "1280", "1344", "1408", "1472", "1536"]
#@markdown **タグのシャッフル** — 通常はオフ。オンにするとTE出力キャッシュを使えず、毎ステップ計算するため遅くなります。
shuffle_tags = False #@param {type:"boolean"}
#@markdown **先頭の固定タグ数** — シャッフル時も動かさないタグ数。`0` なら固定しません。
activation_tags = 1 #@param {type:"integer"}
#@markdown ### 学習回数・保存
#@markdown **繰り返し回数** — 1周の中で各画像を使う回数。
repeats = 3 #@param {type:"integer"}
#@markdown **エポック数** — データ全体を学習する周回数。
epochs = 10 #@param {type:"integer"}
#@markdown **バッチサイズ** — 同時に処理する画像数。メモリ不足なら `1`。
batch_size = 1 #@param {type:"integer"}
#@markdown **保存間隔** — 何エポックごとに保存するか。
save_every_n_epochs = 1 #@param {type:"integer"}
#@markdown **途中ファイルの保持数** — 直近に保存したLoRAを何個残すか。最終LoRAは別に保存します。
keep_only_last_n_epochs = 10 #@param {type:"integer"}
#@markdown #### 総stepsの試算
#@markdown **画像枚数（試算専用）** — 上の回数設定で計算します。学習する画像の枚数は変更しません。
image_count = 0 #@param {type:"integer"}

_session = current_session(globals())
_session.apply_data_settings(
    resolution=int(image_size),
    shuffle_tags=shuffle_tags, activation_tags=activation_tags,
    repeats=repeats, epochs=epochs, batch_size=batch_size,
    save_every_n_epochs=save_every_n_epochs, keep_only_last_n_epochs=keep_only_last_n_epochs,
)
show_step_estimate(image_count, repeats, epochs, batch_size)
'''
    lora = '''#@title ### LoRA（③の続き）
#@markdown **rank** — LoRAの容量。大きいほどメモリ使用量も増えます。
network_dim = 16 #@param {type:"integer"}
#@markdown **alpha** — rankとの比率で学習時の倍率を調整します。
network_alpha = 8 #@param {type:"integer"}
#@markdown **DiT学習率** — Anima本体側のLoRAの学習率です。
unet_lr = "5e-5" #@param {type:"string"}
#@markdown **学習率の変化** — 学習中に学習率をどう変えるか。
lr_scheduler = "constant" #@param ["constant", "cosine", "cosine_with_restarts", "constant_with_warmup", "linear", "polynomial"]

_session = current_session(globals())
if not _session.data_settings_applied:
    raise ValueError("先に「③ 学習設定」の▶で画像・学習回数を反映してください。")
_session.apply_training(
    network_dim=network_dim, network_alpha=network_alpha, unet_lr=unet_lr,
    lr_scheduler=lr_scheduler,
)
_settings, _paths, _report = _session.check()
show_summary(_session, _report)
print("設定を反映しました。④の▶で学習を開始できます。")
'''
    start = '''#@title ## ④ 学習開始
#@markdown **⓪〜③の準備後、この▶を1回押すと学習開始。** 環境構築・必要なモデルの取得も自動で行います。停止は **■**。
#@markdown LoRAは `output`、実行ログは `logs` に保存します。画像とキャプションの学習用コピーや `.npz` などのキャッシュはColabの一時領域だけに置き、元の `dataset` は変更しません。
#@markdown 設定を変えたら、そのセルを再実行してから開始してください。

_results = start_notebook_training(globals())
'''
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": TARGET.name, "provenance": [], "private_outputs": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}, "accelerator": "GPU",
        },
        "cells": [markdown("anima-header", header), form("anima-drive", drive),
                  form("anima-prepare", prepare), form("anima-models", models),
                  form("anima-basic", basic), form("anima-lora", lora), form("anima-start", start)],
    }


if __name__ == "__main__":
    # Native forms remain an internal template; publish only the unified dashboard.
    from build_dark_notebook import build_dark_notebook, TARGET as release_target
    release_target.write_text(json.dumps(build_dark_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(release_target.name)
