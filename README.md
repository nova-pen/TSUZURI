# TSUZURI

**English** · [日本語](README.ja.md) · [한국어](README.ko.md) · [简体中文](README.zh.md)

The name TSUZURI comes from the Japanese verb tsuzuru (綴る), meaning “to write,” and reflects the idea of putting an image’s details into words.

Use TSUZURI to tag images, edit captions, and train an Anima LoRA in Google Colab. If you already have a caption file for each image, you can start with [Anima LoRA Trainer](#using-trainer).

The interface supports 10 languages. It opens in Japanese with the light theme by default. To switch to English, open **Language** at the top of Captioner’s **② Launch** screen or Trainer’s **① Settings** screen and select **English**. Click **Apply settings** to save your language and theme to Drive for next time.

Colab supplies the GPU, so you can train without setting up a training environment on your computer. Your dataset and trained LoRAs go to your own Google Drive.

## Contents

- [Notebooks](#notebooks)
- [Features](#features)
- [Requirements](#requirements)
- [Getting started](#getting-started)
- [Using Captioner](#using-captioner)
- [Using Trainer](#using-trainer)
- [Default training settings](#default-training-settings)
- [Drive folder layout](#drive-folder-layout)
- [FAQ and troubleshooting](#faq-and-troubleshooting)
- [Data and privacy](#data-and-privacy)
- [Documentation and source code](#documentation-and-source-code)
- [License and acknowledgments](#license-and-acknowledgments)

## Notebooks

| Notebook | What you can do |
| --- | --- |
| [Anima Captioner](Anima_Captioner.ipynb) | Check images, generate tags or load existing captions, edit tags, and save `.txt` files. |
| [Anima LoRA Trainer](Anima_LoRA_Trainer.ipynb) | Choose models, adjust training settings, and train and save an Anima LoRA. |

Each notebook works on its own. To use both, point Trainer to the same storage folder and project name you used in Captioner.

```text
Put your images in Google Drive
    ↓
Anima Captioner
Check images → Generate tags or load captions → Edit → Save .txt files
    ↓
Anima LoRA Trainer
Check folders → Select models → Apply settings → Train → Save LoRA
```

## Features

### Anima Captioner

- **Tag images with WD EVA02 Large.** Captioner removes duplicate tags. In **Advanced settings**, you can adjust the general threshold (default `0.35`) and the WD character threshold (default `0.85`) independently.
- **Reuse existing captions.** Load the `.txt` file that matches each image to skip automatic tagging and go straight to editing.
- **Edit alongside the images.** Review up to five images per page. Add or remove tags, edit a caption as plain text, or apply a change to checked images, the current page, or all pages.
- **Review tags by category.** Color-coded rows appear in the order T → A → O → P → C → B → S → M. The S category covers style, medium, color palette, and shading. Category codes and colors only appear on screen.
- **Clean up tag formatting.** Captioner replaces underscores with spaces, removes numeric weights, and puts all tags on one line, separated by a comma and a space.
- **Choose how to save.** Create missing caption files or save changes to existing ones. Captioner backs up each existing file before updating it.

Before saving, check the suggested tags against each image, especially details such as hair color.

### Anima LoRA Trainer

- **Choose your models.** Enter paths to compatible models, search Drive, or download missing models from the official source.
- **Restore your settings.** Trainer saves your latest settings and paths to your personal Drive and restores them the next time you open the controls.
- **Estimate training steps.** Trainer uses the image count from the image check and recalculates the estimate when you change the count, repeats, epochs, or batch size.
- **Track progress.** Follow elapsed time, estimated time remaining, progress, and `avr_loss`. Expand the training details or log panel when needed.
- **Keep the dataset separate from the cache.** Trainer works on temporary copies of your images and captions and writes the NPZ cache to the Colab runtime.
- **Train in an isolated Python environment.** Trainer uses a pinned training engine commit and fixed versions of key dependencies.

## Requirements

| What you need | Details |
| --- | --- |
| A Google Colab GPU runtime | Training time and whether a run can finish depend on the assigned GPU, available memory, and Colab usage limits. |
| Google Drive | Allow enough space for images, captions, saved models, and trained LoRAs. |
| Training images | Both notebooks support PNG, JPG, JPEG, and WebP. |
| A matching `.txt` file for each image | Create captions with Captioner or use your own. For example, pair `image01.png` with `image01.txt`. |
| An internet connection | The first run downloads packages and models. |

Both notebooks check the contents of image files. Captioner reads PNG, JPEG, and WebP. Trainer also reads BMP. If the extension and contents differ, the notebook can read a supported format without renaming the file. It rejects unsupported contents even if the extension looks valid.

Trainer uses three models.

| Field | Role | Official filename |
| --- | --- | --- |
| Checkpoint | Anima diffusion transformer (DiT) | `anima-base-v1.0.safetensors` |
| CLIP | Qwen3 text encoder | `qwen_3_06b_base.safetensors` |
| VAE | Qwen-Image VAE | `qwen_image_vae.safetensors` |

The official files come from [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima). If you supply your own files, the **CLIP** field requires an Anima-compatible Qwen3 text encoder. For a derivative checkpoint, check its compatibility with Anima and its terms of use. Compatibility varies across derivatives.

## Getting started

1. Download the `.ipynb` file you need from [Notebooks](#notebooks).
2. In [Google Colab](https://colab.research.google.com/), choose **File → Open notebook → Upload** and select the file.
3. Select a GPU runtime and run the cells from top to bottom.

Each notebook includes its interface and code. You only need to upload the notebook itself. Use separate Colab runtimes for Captioner and Trainer.

## Using Captioner

Run **⓪ Connect Drive → ① Prepare → ② Launch** in order.

1. **Open a project.** Enter a LoRA name in `project_name`. Click **Create folders** for a new project or **Open existing folder** for an existing one.
2. **Check the images.** Put the images directly in `dataset` and click **Check images**. Check the total number of images, how many have matching captions, and how many failed to load.
3. **Generate or load tags.** Enter any trigger words in `activation_tags` and click **Run tagging**. To reuse captions, click **Load existing txt (skip tagging)**.
4. **Review and edit.** Go through the images five at a time. Remove unwanted tags and add any that are missing. Before applying a batch edit, check which images you selected.
5. **Save your work.** Click **Create new txt** for missing captions or **Save to existing txt** for edits to existing files.

For a single trigger word, enter `A`. For multiple trigger words, use a comma between them, as in `A, B`. You can also leave the field blank. When loading existing captions, Captioner may suggest trigger words based on common leading tags after excluding ordinary tags. Check the suggestions before using them.

| Code | Category |
| --- | --- |
| T | Trigger |
| A | Appearance |
| O | Outfit |
| P | Pose |
| C | Composition |
| B | Background |
| S | Style |
| M | Other |

For example, Captioner turns `(long_hair:1.3), blue_eyes` into `long hair, blue eyes`. The categories help you review the result.

**Tags and edits are not saved automatically.** Each click on **Run tagging** analyzes the images again, even when the model is cached. Save any results you want to keep to `.txt` files before closing the runtime.

## Using Trainer

Run **⓪ Connect Drive → ① Settings → ② Start training** in order.

1. **Set the project name and storage folder.** Use **Create folders** for a new project. Put the images and matching `.txt` files directly in `dataset`. If you already did this in Captioner, just enter the same `project_name` and `loras_storage_path`. Click **Check folders**, then **Check images**.
2. **Select the models.** Enter the paths or click **Search & fill**. The search fills empty fields only. If it finds several matches, use the ▼ menu in the path field to choose one.
3. **Download official models if needed.** Both download buttons fill in all three paths and replace any paths already entered. If you want to use a custom model, enter its path after the download.
   - **Download missing models** saves the files to Drive and reuses verified copies already there.
   - **Download missing models temporarily** keeps the files in the Colab runtime. Closing the tab may leave them available. You will need to download them again if Colab deletes or replaces the runtime.
4. **Review the training settings.** Check the resolution, repeats, epochs, batch size, LoRA rank and alpha, learning rate, and estimated step count.
5. **Apply the settings.** Click **Apply settings** and wait for **Applied**. Restored or automatically saved settings still need to be applied to the current run.
6. **Start training.** Click ▶ in cell ②. To stop, click ■ in Colab. When training finishes, check the LoRA in your Drive `output` folder. Then choose **Runtime → Disconnect and delete runtime** in Colab. A connected GPU runtime can keep using your quota after training ends.

When you run cell ②, Trainer uses the paths you entered and downloads official models for empty fields only. If a path you entered is invalid, training stops.

For official downloads, Trainer verifies each file against a pinned hash and saves only the `.safetensors` weights. It does not create a separate JSON download record.

## Default training settings

| Setting | Default | What it controls |
| --- | --- | --- |
| Image size (`resolution`) | 1024 px | Choose from 512 to 1536 px in increments of 64 px. |
| `repeats` | 3 | Number of times each image is used per epoch. |
| `epochs` | 10 | Number of passes through the dataset. |
| `batch_size` | 1 | Images per update. |
| `save_every_n_epochs` | 1 | How often Trainer saves an intermediate LoRA, in epochs. |
| `keep_only_last_n_epochs` | 10 | Number of recent intermediate LoRAs to keep. |
| Rank / alpha (`network_dim` / `network_alpha`) | 16 / 8 | LoRA capacity and scaling. |
| DiT learning rate (`unet_lr`) | `5e-5` | Learning rate for the LoRA on Anima’s DiT. |
| `lr_scheduler` | `constant` | How the learning rate changes during training. |
| `lr_warmup_percent` | 5% | Appears for schedulers other than `constant`. Set to 0 to disable warmup. |
| `lr_scheduler_num_cycles` | 3 | Number of cycles for `cosine_with_restarts`. |
| `lr_scheduler_power` | 3 | Decay exponent for `polynomial`. |
| `precision` | Mixed fp16 | Other options include mixed bf16, fp32, and experimental full fp16 or full bf16. |
| `optimizer` | AdamW8bit | Nine options across the AdamW, PagedAdamW, Lion, SGD, and Adafactor families. |
| `momentum` | 0.9 | Appears for SGD variants. |
| `shuffle_tags` | Off | Enabling this disables text encoder output caching. |
| `gradient_checkpointing` | On | Saves VRAM by repeating some computations. Turning it off can speed up training if there is enough VRAM. |
| `activation_tags` | 1 | Number of leading tags to keep in place when shuffling. |

Start with a small dataset and check the output. The best settings depend on your images and your goal.

In cell ①, find `gradient_checkpointing` under **4. LoRA**. Start with it on. If you have VRAM to spare at your chosen resolution and batch size, try turning it off. If you run out of memory, turn it back on, click **Apply settings**, and run ② again.

Trainer estimates the step count as `ceil(image count × repeats ÷ batch_size) × epochs`. With 34 images, 3 repeats, 10 epochs, and a batch size of 1, the estimate is 1,020 steps. Grouping images by aspect ratio can change the actual count. Changing **Image count (estimate only)** affects only the estimate. Your training dataset stays the same.

## Drive folder layout

Both notebooks can share the same `loras_storage` folder. They reuse existing folders.

```text
MyDrive/
└── loras_storage/
    ├── Checkpoint/
    ├── CLIP/
    ├── VAE/
    ├── .anima_captioner/
    │   └── ui_settings.json   Captioner language and theme
    ├── .anima_lora_trainer/
    │   └── ui_settings.json   Trainer settings
    └── Training/
        └── <project_name>/
            ├── dataset/       Images and matching .txt files
            ├── output/        Trained LoRAs
            ├── logs/          Training logs and settings
            └── .anima_tagger/
                └── backups/   Backups of existing captions before edits are saved
```

Captioner creates `backups` when needed. Trainer writes the latest settings to `MyDrive/loras_storage/.anima_lora_trainer/ui_settings.json`. If you choose a different storage folder, Trainer restores that path from this settings file the next time you open it.

**Training overwrites LoRAs with the same filename.** Intermediate files have names such as `my_lora-000001.safetensors`. Rename or move any previous results you want to keep before training again.

Trainer writes new NPZ files to a cache in the runtime and removes the cache when the run ends. Deleting the runtime also clears its temporary files. Trainer skips any NPZ files already in `dataset` when copying training data from Drive.

## FAQ and troubleshooting

### Do I need a powerful GPU on my computer?

No. Training runs on Colab’s GPU. Your local GPU has no effect on training speed. Colab’s usage limits and the GPU it assigns may restrict the memory or time available for a run.

### Do I need to tag the images again if I have captions?

No. Click **Check images** in Captioner, then **Load existing txt (skip tagging)**. This skips images with no matching `.txt` file. If the captions are ready, you can go straight to Trainer.

### Should I enter trigger words in Trainer if they are already in my captions?

Enter them if you want Trainer to put them first and remove duplicates in the temporary training copy. The original files stay unchanged. Leave the field blank to use the existing captions as they are.

### Why can’t I start training after restoring my settings?

In cell ①, click **Apply settings**. Saving to Drive and applying settings to the current run are separate actions. Apply them again whenever you change a setting or rerun cell ①.

### Training is slow or runs out of memory. What should I check?

Check the resolution, batch size, rank, and total steps. Training targets the LoRA layers on the DiT. With tag shuffling enabled, Trainer has to recompute text encoder outputs, which adds work. Captioner’s tagging thresholds are separate from Trainer’s training settings.

### What should I do if Captioner shows a warning in cell ①?

If setup fails, Captioner opens the log below the error message and stops before launch. If setup succeeds with warnings, expand **▶ Setup logs** to read them. On the first run, the label may appear in Japanese as **エラーログ**. The panel appears only when there is a log. Captioner masks private paths in the displayed log.

### Training stopped with a CUDA or 8-bit optimizer error. What should I do?

Open **▶ Detailed logs (tail)**. Trainer pins PyTorch and bitsandbytes in its own environment. Colab manages the base Python installation and GPU drivers. Compatibility can vary, and Trainer does not automatically switch optimizers after an 8-bit error. If you have modified the runtime, try the steps again in a fresh one.

## Data and privacy

The notebook files contain no model weights, datasets, personal settings, or execution logs. The default paths point to your own Google Drive.

Connecting Drive gives the notebook code access to your mounted Drive. Back up important data and review the code and its download sources before running it. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

The notebooks mask private paths and credentials in error messages. Path fields, folder listings, settings, and training records on Drive may still contain personal information. Review logs, screenshots, and field values before sharing them in an issue. Avoid posting a notebook with saved outputs or a complete set of settings files.

## Documentation and source code

The following guides and notices are in Japanese.

- [Usage guide](docs/USAGE.md)
- [Development and rebuilding the notebooks](docs/DEVELOPMENT.md)
- [Publishing and update checklist](docs/PUBLISHING.md)
- [Third-party code, models, and licenses](THIRD_PARTY_NOTICES.md)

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
├── tests/                 Offline tests for tagging, the interface, and file handling
└── build_notebooks.py
```

You only need the `.ipynb` files for the tools you use. The `src` directory and build script are for maintaining or customizing the notebooks. See the [usage guide](docs/USAGE.md) for pinned versions and other details.

## License and acknowledgments

TSUZURI’s original code and notebooks are licensed under **GPL-3.0-only**. Copyright (C) 2026 Novapen. See [LICENSE](LICENSE) for the full terms.

Third-party code and models have their own terms. The terms that apply to the models, training images, and LoRAs you train remain in effect. See the [third-party notices](THIRD_PARTY_NOTICES.md) and the terms provided by each source.

**Built on NVIDIA Cosmos**

Thanks to the teams behind the training engine, models, and projects that informed the design of TSUZURI.

- [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) provides the official Anima models.
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) provides the training engine for Anima.
- Captioner uses [WD EVA02 Large](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) by SmilingWolf for automatic tagging.

TSUZURI is an independent project and is not an official tool of Anima or any of the projects listed above.
