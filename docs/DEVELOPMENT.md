# TSUZURI — 保守用ソースと再生成

Copyright (C) 2026 Novapen。自作コードはGPLv3（GPL-3.0-only）です。[LICENSE](../LICENSE) と [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) を確認してください。

```text
src/
├── ui_translations.py  追加8言語の訳文と対応言語
├── ui_i18n.py       Pythonの表示文言・言語状態
├── ui_i18n.js       表示だけを更新するブラウザー側の処理
├── tagger/           Python実装・HTML・CSS・JavaScript・生成スクリプト
└── trainer/          Python実装・HTML・JavaScript・生成スクリプト
build_notebooks.py    2つの配布用ノートブックを再生成
```

公開名はAnima Captionerです。内部のソース名・コールバック名・バックアップフォルダー名は変更せず、既存データの参照方法を維持しています。

両ノートブックは日本語・英語・ドイツ語・フランス語・ポルトガル語・ロシア語・インドネシア語・スペイン語・中国語（簡体字）・韓国語の言語選択に対応します。`src/ui_translations.py` に同梱した訳文を `src/ui_i18n.py` と `src/ui_i18n.js` で表示します。動的な文言は番号付きの差し込み位置を使い、値を翻訳文の検索に使いません。切り替え時は対象の表示だけを更新し、入力欄・画像カード・設定・タグは作り直しません。タグ本文・入力値・保存設定のキー・モデル名は翻訳せず、外部の学習エンジンやライブラリのログは原文を保持します。Colab自体が描画するセルタイトルは「日本語 / English」で併記し、セル説明も日英共通です。初回は日本語・ライトモードで開始し、保存済みの言語・テーマカラーは画面起動時に復元します。言語選択はCaptionerでは②の操作画面、Trainerでは①の設定画面にまとめます。両ノートブックとも冒頭は名前の行と、日本語・英語の説明を1段落ずつ配置します（Colabの表は配色と文字サイズを変えられず読みにくいため使いません）。⓪〜②のセル説明は「日本語（English）」の1行にそろえます。進捗やエラー時の案内は、言語を切り替えられる実行後の表示に任せます。外部翻訳サービスは使いません。

設定項目は英語では正式な引数名、ほかの言語では「現地語（引数名）」を基本に表示します。モデル名・引数の値はそのまま維持します。Checkpointの説明も選択した言語で括弧内にまとめます。LoRA名と先頭の固定タグ数の英語表記は、それぞれ「project_name」「activation_tags」だけにし、トリガーワードの複数入力の案内は項目名の括弧内にまとめます。入力値・設定キーは変更しません。

Trainerのschedulerに応じて、`lr_warmup_percent`（constant以外）、`lr_scheduler_num_cycles`（cosine_with_restarts）、`lr_scheduler_power`（polynomial）の入力を表示します。SGD系では `optimizer_momentum` も表示します。非表示の値も下書きには保存し、学習設定へは有効な項目だけを反映します。割合は学習エンジンの `lr_warmup_steps` へ小数として渡し、constantは0にします。旧保存設定にウォームアップ割合がなければ、従来どおりcosineは0%、ほかは5%として復元します。計算精度は `precision`、optimizerは `optimizer` に保存し、未保存時の初期値はそれぞれautoとAdamW8bitです。

precisionの既存値fp16／bf16は混合精度のまま保持します。fp32は `mixed_precision=no`、full_fp16／full_bf16は対応する混合精度とfullフラグの組合せへ変換します。bf16系はGPU対応を検証します。optimizerは固定エンジンの依存に含まれる9種類に限定し、任意のモジュール名は受け付けません。AdamW系のbetasをSGDやAdafactorへ渡さず、Adafactorはrelative_step=False・scale_parameter=False・warmup_init=False・max_grad_norm=0で明示的な学習率を使います。

Trainerの一時モデル取得は `/content/anima_temporary_models` 内のCheckpoint・CLIP・VAEへ保存します。一時取得のコールバックは保存先を引数に受け取らず、固定保存先のリンク・マウント・参照先変更を検査します。ダウンロード中の作業領域も同じローカル保存先に固定し、TMPDIRやHugging Faceのキャッシュ設定がDriveを指していてもモデルをDriveへ書き込まないよう、一時取得の子プロセスではHub・Xetのキャッシュ先もローカルに固定します。通常取得と同じ固定リビジョン・SHA-256検証・既存ファイル保護を使い、同一ランタイム内の検証済みモデルは再利用します。取得したパスは通常のモデル入力と同じく下書きへ保存します。モデルが消えた後は利用者が一時取得ボタンを押して再取得します。タブを閉じた瞬間の削除は行いません。

Captionerは別の保存先の画面が開いた時点で、読み込み済みの推論モデルを新しい画面へ引き継ぎ、前の画面からは外します。タグ付け中は保存先を切り替えられません。同じ保存先を開き直した場合はモデルと編集状態を再利用します。①「準備」を再実行した後は、前の画面のアプリとモデルを再利用せず、新しく作り直します。

利用者はColabで `.ipynb` を開くだけで使えます。以下はソースを変更する人向けの手順です。

1. ソースを変更します。Captionerのモデル・データ操作は `src/tagger/model.py` と `anima_tagger.py`、Trainerの学習処理は `src/trainer/trainer.py` にあります。
2. リポジトリ直下で、Python 3.10以上を使って次を実行します。

```console
python build_notebooks.py
```

生成処理はPython標準ライブラリだけを使います。モデル取得・Drive接続・依存インストール・学習は実行しません。リポジトリ直下の `Anima_Captioner.ipynb` と `Anima_LoRA_Trainer.ipynb` を上書きするので、再生成前に必要な変更を保管してください。

3. 出力や個人情報を含まないことを確認し、変更したノートブックを新しいColabランタイムで動作確認します。

ノートブックへ直接加えた変更は再生成で失われます。保守用ソースを編集してください。Captionerの `requirements.txt` やTrainerの固定版指定を変更する場合は、互換性・上流の条件・ハッシュ検証も確認します。

画像処理は両ノートブックともPillow 13.0.0へ固定し、独立したPythonプロセスで行います。Trainerは学習専用環境、Captionerは `src/tagger/image_worker.py` の画像処理専用環境を使います。Colab側のPillowは更新・再読み込みしません。Captionerは画像の確認・重複検査をまとめて処理し、タグ付けでは推論バッチごとに前処理します。WD EVA02 Large用に透過部分と余白を白で埋め、正方形の画像をバイキュービック法で入力サイズに変換します。長辺が4096pxを超える場合は余白を追加する前に長辺4096pxへ等比縮小し、作業用の正方形を最大4096×4096pxに抑えます。元画像は変更しません。画像処理側から受け取ったRGBの画素を推論側でBGR順に並べてONNXモデルへ渡します。一時データはランタイム内で処理後に削除し、画像やtxtを外部へ送信しません。実行にはPython 3.11以上が必要で、固定したTrainerの学習環境は3.11〜3.13を対象とします。

Trainerの進捗表示は、通常の表示IDによる更新に加え、同じセル内の表示に学習ごとの識別子と更新番号を付けます。再接続時に重複が復元された場合は最新の表示だけを残します。通常更新でセル全体を消去しません。表示の回帰検証は `python -B -m unittest discover -s tests -p test_training_display.py` で実行できます（IPythonとNode.jsを使用）。実際のColabでは学習中のタブ再読み込み・閉じて再接続も確認してください。

画風分類の検証は `python -B -m unittest discover -s tests`、表示・削除操作の検証は `node tests/test_style_ui.cjs` で実行できます。前者はPillow 13.0.0・NumPy・IPythonを備えた仮想環境、後者はNode.jsを使用します。両ノートブックの画像検査テストはその仮想環境のPythonで独立したプロセスを起動し、古いPillowが親プロセスに残る状態も検証します。テストは一時画像と模擬のColab接続を使い、モデル取得・推論・Drive接続は行いません。

改造版を配布する場合は、GPL本文・該当する著作権表示・第三者表記を保持し、変更したことを明示して対応するソースを提供してください。画像・学習データ・個人設定・ログ・モデル本体は、保守用ソースとして追加しないでください。

画風（S）と背景（B）を含む自動分類は、`src/tagger/captioner_tag_dictionary.json` の1つの辞書で管理します。タグの大文字・小文字、空白、アンダースコアなどをそろえて照合し、辞書にないタグはその他（M）になります。利用者が指定した分類やトリガーは辞書より優先されます。辞書は生成時にCaptionerに内蔵されるため、配布ipynbは単体で動作します。

タグ名の一部である `:3` や `7:08` などのコロンと数字は、txtの読み込み・編集・保存で保持します。`(soft_shading:1.3)` のような重み指定は取り除きます。
