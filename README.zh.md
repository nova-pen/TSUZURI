# TSUZURI

[English](README.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **简体中文**

TSUZURI 这个名字源自日语动词“綴る”（つづる），意在用文字描绘图像的特征。

使用 TSUZURI，你可以为图像自动生成标签，逐张或批量编辑标签，再用整理好的数据集训练 Anima LoRA。如果每张图像都已有配套的 `.txt` 标签文件，可以直接从 [Anima LoRA Trainer](#使用-trainer) 开始。

操作界面支持 10 种语言，首次打开时默认使用日语和浅色模式。要切换到简体中文，请在 Captioner 的 **② Launch** 或 Trainer 的 **① Settings** 界面顶部找到 **Language**，选择 **简体中文**。点击 **应用设置** 后，语言和主题颜色会保存到 Google 云端硬盘（Drive），下次打开时自动恢复。

训练使用 Colab 的 GPU，无需在本机搭建训练环境。数据集和训练好的 LoRA 都保存在你自己的 Drive 中。

## 目录

- [笔记本](#笔记本)
- [主要功能](#主要功能)
- [准备工作](#准备工作)
- [快速开始](#快速开始)
- [使用 Captioner](#使用-captioner)
- [使用 Trainer](#使用-trainer)
- [默认训练设置](#默认训练设置)
- [Drive 文件夹结构](#drive-文件夹结构)
- [常见问题与故障排查](#常见问题与故障排查)
- [数据与隐私](#数据与隐私)
- [文档与源代码](#文档与源代码)
- [许可证与致谢](#许可证与致谢)

## 笔记本

| 笔记本 | 用途 |
| --- | --- |
| [Anima Captioner](Anima_Captioner.ipynb) | 检查图像，自动生成标签或加载已有标签，编辑后保存为 `.txt` 文件。 |
| [Anima LoRA Trainer](Anima_LoRA_Trainer.ipynb) | 选择模型，调整训练参数，训练并保存 Anima LoRA。 |

两个笔记本可以单独使用。如果想在 Trainer 中接着使用 Captioner 准备的数据集，请在两边填写相同的保存文件夹和 LoRA 名称。

```text
将图像放入 Google Drive
    ↓
Anima Captioner
检查图像 → 生成标签或加载已有标签 → 编辑 → 保存 .txt 文件
    ↓
Anima LoRA Trainer
检查文件夹 → 选择模型 → 应用设置 → 训练 → 保存 LoRA
```

## 主要功能

### Anima Captioner

- Captioner 使用 **WD EVA02 Large** 自动打标签并去除重复项。在 **高级设置** 中可以分别调整一般标签阈值（默认 `0.35`）和 WD 角色阈值（默认 `0.85`）。
- 想要**沿用已有标签**时，加载与图像同名的 `.txt` 文件即可跳过自动打标签的步骤，直接检查和编辑。
- 每页最多显示 5 张图像，方便**对照图像编辑标签**。可以逐张增删标签或直接编辑文本，也可以批量修改已勾选的图像、当前页的图像或所有页面的图像。
- 标签**按类别分行显示**，顺序为 T → A → O → P → C → B → S → M，每类使用不同的颜色。S 类包括画风、绘画材料、色调和明暗等。分类字母和颜色仅用于界面显示。
- Captioner 会**统一标签格式**，将下划线换成空格，去掉数值权重，再用英文逗号和一个空格分隔各个标签，整理成一行。
- 保存时可选择**新建或更新标签文件**。前者只为缺少标签文件的图像新建 `.txt`，后者会先备份原文件，再写入更改。

保存前，请对照图像检查自动生成的标签，尤其是发色等细节。

### Anima LoRA Trainer

- 可以**指定自己的模型**，直接输入兼容模型的路径或在 Drive 中搜索。缺失的模型可以从官方来源下载。
- Trainer 会将最新设置和路径保存到个人 Drive，下次打开时**自动恢复上次的设置**。
- Trainer 会根据检查图像时统计的数量**估算总步数**。修改图像数量、重复次数、训练轮数或批次大小后，估算结果会随之更新。
- 训练期间可以查看**已用时间、预计剩余时间、进度和 `avr_loss`**。需要时可以展开训练详情和日志。
- 训练使用**图像和标签文件的临时副本**。NPZ 缓存单独保存在 Colab 运行时中，不会写入原始数据集。
- Trainer 在**独立的 Python 环境**中运行，训练引擎的 Git 提交和主要依赖包的版本均已固定。

## 准备工作

| 所需资源 | 说明 |
| --- | --- |
| Google Colab GPU 运行时 | 能否完成训练及所需时间取决于分配到的 GPU、可用内存和 Colab 使用额度。 |
| Google Drive | 请为图像、标签文件、模型和训练好的 LoRA 预留足够的空间。 |
| 训练图像 | 两个笔记本都支持 PNG、JPG、JPEG 和 WebP。 |
| 与每张图像同名的 `.txt` 文件 | 可以用 Captioner 创建，也可以使用已有文件。例如，`image01.png` 对应 `image01.txt`。 |
| 网络连接 | 首次运行时需要下载依赖包和模型。 |

两个笔记本都会检查图像文件的实际格式。Captioner 支持 PNG、JPEG 和 WebP，Trainer 还支持 BMP。只要实际格式受支持，即使扩展名与内容不符，也能读取文件并保留原文件名。如果实际格式不受支持，即使扩展名正确也会拒绝读取。

Trainer 需要以下三种模型。

| 界面字段 | 用途 | 官方文件名 |
| --- | --- | --- |
| Checkpoint | Anima 的扩散模型主干（DiT） | `anima-base-v1.0.safetensors` |
| CLIP | Qwen3 文本编码器 | `qwen_3_06b_base.safetensors` |
| VAE | Qwen-Image VAE | `qwen_image_vae.safetensors` |

官方模型来自 [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima)。自行准备模型时，**CLIP** 一栏需要填写与 Anima 兼容的 Qwen3 文本编码器路径。不同衍生模型的兼容性可能不同，使用前请确认相应的 Checkpoint 是否支持 Anima，并查看其使用条款。

## 快速开始

1. 从[笔记本](#笔记本)一节下载需要的 `.ipynb` 文件。
2. 打开 [Google Colab](https://colab.research.google.com/)，选择 **File → Open notebook → Upload**（文件 → 打开笔记本 → 上传），然后选中下载的文件。
3. 选择 GPU 运行时，从上到下依次运行各个单元格。

每个笔记本都内置了操作界面和代码，只需上传相应的 `.ipynb` 文件。请为 Captioner 和 Trainer 分别使用独立的 Colab 运行时。

## 使用 Captioner

依次运行 **⓪ 连接 Drive（Connect Drive）→ ① 准备环境（Prepare）→ ② 启动（Launch）**。

1. 在 **LoRA名称**（`project_name`）中输入项目名称。新项目点击 **创建文件夹**，已有项目点击 **打开已有文件夹**。
2. 把图像直接放在 `dataset` 文件夹下，点击 **检查图像**。检查结果会显示图像总数、有对应标签文件的图像数，以及加载失败的图像数。
3. 要自动生成标签，请在 **激活标签**（`activation_tags`）中填入需要的触发词，然后点击 **开始标签生成**。如果已有标签文件，请点击 **加载已有txt（跳过标签生成）**。
4. 在 **检查、编辑与保存** 区域对照图像检查标签，每页最多 5 张。删除多余的标签，补上遗漏的标签。批量编辑前，请先确认选中的图像范围。
5. 对于还没有标签文件的图像，点击 **新建txt**。如果修改了已有标签，点击 **保存更改到已有txt**。

只有一个触发词时，直接输入该词即可，例如 `A`。多个触发词请用英文逗号和空格分隔，例如 `A, B`。不需要触发词时可以留空。加载已有标签文件时，Captioner 会排除常规标签，并可能将多个文件开头共有的标签列为候选触发词。请确认这些候选词是否符合你的需要。

| 代号 | 分类 |
| --- | --- |
| T | 触发词 |
| A | 外观 |
| O | 服装 |
| P | 动作 |
| C | 构图 |
| B | 背景 |
| S | 画风 |
| M | 其他 |

例如，Captioner 会将 `(long_hair:1.3), blue_eyes` 整理为 `long hair, blue eyes`。检查标签时，可以参考界面上的分类。

**标签和编辑结果不会自动保存。** 即使下载的模型已缓存，每次点击 **开始标签生成** 都会重新分析图像。关闭运行时前，请将需要保留的结果保存为 `.txt` 文件。

## 使用 Trainer

依次运行 **⓪ 连接 Drive（Connect Drive）→ ① 设置（Settings）→ ② 开始训练（Start training）**。

1. 填写 **LoRA名称**（`project_name`）和 **保存文件夹**（`loras_storage_path`）。如果已在 Captioner 中准备好数据集，请填写相同的名称和路径。如果是新项目，请点击 **创建文件夹**，把图像和同名的 `.txt` 文件直接放在 `dataset` 下。依次点击 **检查文件夹** 和 **检查图像**。
2. 手动输入模型路径，或点击 **搜索并自动填写**。搜索只会填充空白字段。如果找到多个候选文件，点击路径栏中的 ▼ 进行选择。
3. 如需下载官方模型，请选择以下任一方式。两个按钮都会自动填入三个模型的路径，**覆盖已经填写的路径**。如果想使用自己的模型，请在下载完成后再输入该模型的路径。
   - **下载缺失模型** 会把模型保存到 Drive。如果 Drive 中已有通过校验的官方模型，Trainer 会直接复用。
   - **临时下载缺失模型** 只会把模型保存在 Colab 运行时中。关闭浏览器标签页后，文件可能仍然存在。运行时被删除或重新分配后，需要再次下载。
4. 确认**训练参数和预计总步数**。重点检查图像分辨率、重复次数、训练轮数、批次大小、LoRA 的 rank 和 alpha 以及学习率。
5. 点击 **应用设置**，等待界面显示 **已应用**。即使设置已自动保存或从 Drive 恢复，也需要将其应用到本次训练。
6. 点击 ② 单元格的 ▶ **开始训练**。如需中途停止，点击 Colab 的 ■。训练完成后，先在 Drive 的 `output` 文件夹中确认已生成 LoRA，再在 Colab 菜单中选择 **Runtime → Disconnect and delete runtime**（断开连接并删除运行时）。训练结束后，保持 GPU 运行时连接仍可能消耗使用额度。

运行 ② 时，Trainer 会优先使用你填写的路径，只为留空的字段下载对应的官方模型。如果手动指定的路径无效，训练会停止。

下载官方模型时，Trainer 会用预先固定的哈希值校验文件内容，只保存 `.safetensors` 权重文件，不会另行生成记录下载信息的 JSON 文件。

## 默认训练设置

| 设置 | 默认值 | 说明 |
| --- | --- | --- |
| 图像分辨率（`resolution`） | 1024 px | 可选范围为 512 至 1536 px，每次调整 64 px。 |
| 重复次数（`repeats`） | 3 | 每轮训练中每张图像的使用次数。 |
| 训练轮数（`epochs`） | 10 | 完整遍历数据集的次数。 |
| 批次大小（`batch_size`） | 1 | 每次更新使用的图像数量。 |
| 保存间隔（`save_every_n_epochs`） | 1 | 每隔多少轮保存一次训练中的 LoRA。 |
| 保留最近的检查点数量（`keep_only_last_n_epochs`） | 10 | 默认保留训练过程中最近保存的 10 个 LoRA 版本。 |
| LoRA 维度和系数（`network_dim` / `network_alpha`） | 16 / 8 | 分别控制 LoRA 的表达能力和缩放比例。 |
| DiT 学习率（`unet_lr`） | `5e-5` | 训练 Anima 的 DiT 中的 LoRA 层时使用的学习率。 |
| 学习率调度（`lr_scheduler`） | `constant` | 控制训练过程中学习率的变化方式。 |
| 预热比例（`lr_warmup_percent`） | 5% | 选择 `constant` 以外的调度方式时显示。设为 0 可关闭预热。 |
| 周期数（`lr_scheduler_num_cycles`） | 3 | 选择 `cosine_with_restarts` 时显示。 |
| 衰减指数（`lr_scheduler_power`） | 3 | 选择 `polynomial` 时显示。 |
| 计算精度（`precision`） | 混合精度（fp16） | 还可选择 bf16 混合精度、fp32，以及实验性的全程 fp16 或全程 bf16。 |
| 优化器（`optimizer`） | AdamW8bit | 共 9 种，涵盖 AdamW、PagedAdamW、Lion、SGD 和 Adafactor 系列。 |
| 动量（`momentum`） | 0.9 | 选择 SGD 系列优化器时显示。 |
| 打乱标签（`shuffle_tags`） | 关闭 | 开启后无法缓存文本编码器的输出。 |
| 梯度检查点（`gradient_checkpointing`） | 开启 | 通过重新计算部分结果节省显存。显存充足时，关闭此项可能加快训练。 |
| 开头固定标签数量（`activation_tags`） | 1 | 打乱标签时，开头保留原位的标签个数。 |

合适的参数取决于图像和训练目标。建议先用少量图像试跑，检查输出结果后再调整设置。

在 ① 的 **4. LoRA** 中可以切换 **梯度检查点**。建议先保持开启。如果在当前分辨率和批次大小下还有充足的显存，可以尝试关闭。若出现显存不足，请重新开启，点击 **应用设置**，然后再次运行 ②。

总步数的估算公式为 `向上取整(图像数量 × repeats ÷ batch_size) × epochs`。例如，34 张图像、重复 3 次、训练 10 轮、批次大小为 1 时，预计需要 1,020 步。训练时会按图像宽高比分组，实际步数可能略有差异。修改 **图像数量（仅用于估算）** 只会影响估算结果，不会改变实际参与训练的图像数量。

## Drive 文件夹结构

两个笔记本可以共用同一个 `loras_storage` 文件夹。已经存在的文件夹会继续使用。

```text
MyDrive/
└── loras_storage/
    ├── Checkpoint/
    ├── CLIP/
    ├── VAE/
    ├── .anima_captioner/
    │   └── ui_settings.json   Captioner 的语言和主题颜色
    ├── .anima_lora_trainer/
    │   └── ui_settings.json   Trainer 的设置
    └── Training/
        └── <project_name>/
            ├── dataset/       训练图像和同名的 .txt 文件
            ├── output/        训练好的 LoRA
            ├── logs/          训练日志和设置记录
            └── .anima_tagger/
                └── backups/   覆盖已有标签文件前创建的备份
```

Captioner 会在需要时创建 `backups` 文件夹。Trainer 会将最新设置写入 `MyDrive/loras_storage/.anima_lora_trainer/ui_settings.json`。即使你指定了其他保存文件夹，Trainer 也会在下次打开时从这个设置文件中恢复相应的路径。

**再次训练会覆盖同名的 LoRA 文件。** 训练过程中保存的文件会带有编号，例如 `my_lora-000001.safetensors`。如果想保留之前的结果，请在重新训练前将文件重命名或移到其他文件夹。

Trainer 将新生成的 NPZ 文件缓存到运行时中，训练结束时会清理缓存。删除运行时也会清除其中的临时文件。从 Drive 复制训练数据时，Trainer 会跳过 `dataset` 中已有的 NPZ 文件。

## 常见问题与故障排查

### 我的电脑需要高性能显卡吗？

不需要。训练使用 Colab 的 GPU，本机显卡的性能不会影响训练速度。可用显存和运行时间取决于 Colab 分配的 GPU 和使用额度。

### 已经有标签文件了，还要重新生成标签吗？

不需要。在 Captioner 中点击 **检查图像**，再点击 **加载已有txt（跳过标签生成）**。这一步会跳过没有同名 `.txt` 文件的图像。如果标签已经整理好，也可以直接使用 Trainer。

### 标签文件里已经有触发词，还要在 Trainer 中填写吗？

如果希望把指定的触发词放在最前面并去除重复项，可以在 Trainer 中填写。Trainer 只会调整训练用的临时副本，原始 `.txt` 文件保持不变。如果想原样使用已有标签，请将触发词栏留空。

### 为什么恢复设置后仍然无法开始训练？

请在 ① 的界面中点击 **应用设置**。将设置保存到 Drive 和将设置应用到本次训练是两个独立的操作。每次修改设置或重新运行 ① 后，都需要再次应用设置。

### 训练速度慢或显存不足时，该检查哪些设置？

先检查图像分辨率、批次大小、LoRA 维度（rank）和总步数。训练对象是 DiT 上的 LoRA 层。开启 **打乱标签** 后，Trainer 需要重新计算文本编码器的输出，计算量会增加。Captioner 中的标签阈值只影响标签生成，训练参数需要在 Trainer 中调整。

### Captioner 在 ① 准备阶段出现警告，怎么办？

如果准备失败，Captioner 会在错误消息下方自动展开日志，并停止启动流程。如果准备成功但仍有警告，可以展开 **▶ エラーログ** 或 **▶ Setup logs** 查看。没有日志时，这个区域不会显示。日志中的个人路径等信息会被遮盖。

### 训练因 CUDA 或 8 位优化器报错而停止，怎么办？

展开 **▶ 详细日志（末尾）** 查看错误信息。Trainer 在独立环境中固定了 PyTorch 和 bitsandbytes 的版本。基础 Python 环境和 GPU 驱动由 Colab 管理，兼容性可能随环境而变化。8 位优化器报错时，Trainer 不会自动切换到其他优化器。如果你修改过运行环境，请尝试在新的运行时中从头执行各个步骤。

## 数据与隐私

发布的笔记本不包含模型权重、数据集、个人设置或运行日志。默认路径指向你自己的 Google Drive。

授权连接 Drive 后，笔记本中的代码可以访问已挂载的云端硬盘。运行前请备份重要数据，检查代码及其下载来源。详情请参阅 [Colab 官方常见问题](https://research.google.com/colaboratory/faq.html)。

两个笔记本都会遮盖错误消息中的个人路径和身份验证信息。路径输入框、文件夹列表以及 Drive 中的设置和训练记录仍可能包含个人信息。在 GitHub 等平台提交问题前，请先检查日志、截图和输入内容中是否含有隐私信息。请勿直接公开保留了运行输出的笔记本或整套设置文件。

## 文档与源代码

以下指南和声明使用日语编写。

- [使用指南](docs/USAGE.md)
- [开发与重新生成笔记本](docs/DEVELOPMENT.md)
- [发布与更新检查清单](docs/PUBLISHING.md)
- [第三方代码、模型和许可证](THIRD_PARTY_NOTICES.md)

```text
TSUZURI/
├── Anima_Captioner.ipynb
├── Anima_LoRA_Trainer.ipynb
├── README.md
├── README.ja.md
├── README.ko.md
├── README.zh.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── docs/
│   ├── USAGE.md
│   ├── DEVELOPMENT.md
│   └── PUBLISHING.md
├── src/
│   ├── tagger/
│   └── trainer/
├── tests/                 标签分类、操作界面和文件处理的离线测试
└── build_notebooks.py
```

使用时只需下载对应的 `.ipynb` 文件。`src` 目录和构建脚本供维护或修改笔记本时使用。有关固定版本列表等详细信息，请参阅[使用指南](docs/USAGE.md)。

## 许可证与致谢

TSUZURI 的原创代码和笔记本采用 **GPL-3.0-only** 许可证。Copyright (C) 2026 Novapen。完整条款请参阅 [LICENSE](LICENSE)。

第三方代码和模型各有相应的使用条款。模型、训练图像以及训练生成的 LoRA 仍受各自使用条款的约束。详情请参阅[第三方声明](THIRD_PARTY_NOTICES.md)以及各发布方提供的条款。

**Built on NVIDIA Cosmos**

感谢训练引擎和模型的开发团队，也感谢为 TSUZURI 的设计提供参考的各个项目。

- [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) 提供 Anima 官方模型。
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) 提供 Anima 的训练引擎。
- 自动打标签使用 SmilingWolf 的 [WD EVA02 Large](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)。

TSUZURI 是独立项目，并非 Anima 或上述项目的官方工具。
