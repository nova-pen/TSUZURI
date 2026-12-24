# 第三者の取得物・参考元

このフォルダーは2つのColabノートブックと、その保守用ソース・生成スクリプトを収録しています。自作コードのライセンスはGPLv3（GPL-3.0-only）、著作権表示はCopyright (C) 2026 Novapenです。モデルの重み、sd-scriptsのリポジトリ本体、依存パッケージは同梱せず、必要に応じて実行時に取得します。本表記は第三者のライセンスを変更しません。

## 学習エンジン

- **kohya-ss/sd-scripts** — Anima LoRA学習に使用します。固定コミットは `cb70b96858477e716a2096292ab8aab433277f38`。上流の著作権表記は kohya-ss、ライセンスはApache-2.0です。[固定コミットのLICENSE.md](https://github.com/kohya-ss/sd-scripts/blob/cb70b96858477e716a2096292ab8aab433277f38/LICENSE.md)

## モデル

| 取得元・固定リビジョン | 使用目的 | 利用条件の確認先 |
| --- | --- | --- |
| [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30) — `f973fc41ec7545364ac9776c2440285f43ff2a30` | Anima本体、Qwen3、Qwen-Image VAEの公式取得先 | [固定版LICENSE.md](https://huggingface.co/circlestone-labs/Anima/blob/f973fc41ec7545364ac9776c2440285f43ff2a30/LICENSE.md)、[固定版モデルカード](https://huggingface.co/circlestone-labs/Anima/blob/f973fc41ec7545364ac9776c2440285f43ff2a30/README.md) |
| [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/tree/b25b82a03f7282e41aa2f257a52c7583b710bd1c) — `b25b82a03f7282e41aa2f257a52c7583b710bd1c` | Captionerの自動タグ付け | [固定版モデルカード](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/blob/b25b82a03f7282e41aa2f257a52c7583b710bd1c/README.md)がApache-2.0を指定 |

### Anima・学習したLoRA・生成画像

固定版のライセンス本文は **CircleStone Labs Non-Commercial License v1.2** です。Anima本体と派生モデルには非商用の条件があり、LoRAも派生モデルの定義に含まれます。次の例外・条件は別に定められています。

- **生成画像**：第2(e)項は、ほかの条件・法令に従うことを前提に商用利用を認めています。
- **個人による派生モデルの販売**：第2(c)項に例外があります。対象はモデルの重みで、有料の製品・ツール・サービス全体への組み込みまで許可するものではありません。
- **モデル・LoRAの再配布**：第3項に従い、ライセンスの写し、指定の帰属・免責表示、派生モデルの変更表示などが必要です。LoRAの配布条件をGPLv3に置き換えるものではありません。

固定版モデルカードは、AnimaがCosmos-Predict2-2B-Text2Imageの派生モデルであり、[NVIDIA Open Model License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)も適用されると明記しています。同契約第3.2項の表示に対応し、次を記載します。

**Built on NVIDIA Cosmos**

上流モデル・派生モデル自体を別途配布する場合は、両ライセンスの再配布条件を確認してください。TSUZURIの配布物にはモデルの重みを含めません。

### Qwen3・Qwen-Image VAE

Trainerは、Animaの固定リポジトリから `split_files/text_encoders/qwen_3_06b_base.safetensors` と `split_files/vae/qwen_image_vae.safetensors` を取得します。

元となる公式プロジェクトのライセンスはApache-2.0です：[Qwen/Qwen3-0.6B-BaseのLICENSE](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/LICENSE)、[Qwen/Qwen-ImageのLICENSE](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/LICENSE)。これは元プロジェクトの条件の確認であり、Anima側の変換済みファイルが元ファイルと同一であることを示すものではありません。再配布する場合は、取得元のAnimaリポジトリの表示と、元プロジェクトの条件を併せて確認してください。

### WD EVA02 Large

WD EVA02 Largeの固定モデルカードは **Apache-2.0** を指定しています。モデルを再配布する場合は、ライセンスの写しや、適用される著作権・NOTICE等の保持条件に従ってください。モデルカードの指定を、別リポジトリの推論サンプルコードのライセンスにまで適用していません。

Captionerの画像前処理では、[SmilingWolfのONNX推論例](https://huggingface.co/spaces/SmilingWolf/wd-tagger/blob/fbd35b187d6e8cb8a00c529d52999f82d6b5193b/app.py)を参考に、画像のサイズや色の並びをモデルの入力形式に合わせています。推論例のソースコードは同梱していません。

## 実行時の依存

タグ分類表のタグ一覧は [DominikDoom/a1111-sd-webui-tagcomplete](https://github.com/DominikDoom/a1111-sd-webui-tagcomplete) の `tags/danbooru.csv` を基にしています。分類はTSUZURI用のルールで付与しています。元リポジトリのMIT License（Copyright (c) 2022 Dominik Reh）の本文と著作権表示を、Captionerの `TAG_DICTIONARY_NOTICE` に収録しています。

PyTorch、torchvision、bitsandbytes、Hugging Face Hub、ONNX Runtime、NumPy、Pillow、safetensors、TensorBoard、および固定sd-scriptsの依存パッケージを利用します。版指定はノートブック内にあります。各パッケージのライセンスは配布元に従い、このノートブックのライセンスで再指定しません。

固定リビジョンのモデルカード・ライセンス本文の確認日：2026-10-18。NVIDIA契約は2025-10-24版を確認しました。取得版や配布内容を変更する場合は条件を再確認してください。
