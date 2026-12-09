# Install and select local models

[Back to the README](../README.md) · [Use TranslatePhone](usage.md)

Run the commands below in **PowerShell**, from the directory containing `README.md` and `tools\setup.ps1`. Close TranslatePhone before installing or updating weights.

## Install for the first time

Use Windows 11 x64, Python 3.13 x64 with the `py` launcher, and `curl.exe`. The tested setup uses an NVIDIA GPU and a compatible driver. The script downloads the portable CUDA build of llama.cpp and installs the pinned Python dependencies in `.venv`. The Windows .NET Framework compiler builds the launcher. [Python for Windows](https://www.python.org/downloads/windows/) · [NVIDIA CUDA driver compatibility](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)

```powershell
py -3.13 --version
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\setup.ps1
```

This setup command installs **all 13 models** on a fresh checkout.

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\setup.ps1 -AllModels
```

| Setup | Download size | Suggested free space before setup |
|---|---:|---:|
| Default models plus runtime archives | About 11.3 GB | 15–20 GB |
| All models plus runtime archives | About 44.5 GB | 55–60 GB |

These are disk and download estimates. Running memory depends on the active models, GPU and context. Downloads use pinned revisions and verify hashes. Internet access is needed for setup. The installed models run locally.

## Download models in an existing installation

Run one of these commands. Launch TranslatePhone again after the installer prints `Verified groups`.

```powershell
# Install or check the default bundle, including the runtime and the smaller translator
.\.venv\Scripts\python.exe .\tools\prepare_models.py

# Install every model and the runtime
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model all

# Add the alternative German speech recognizers
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model whisper-turbo-german whisper-large-v3 moonshine-de

# Add the alternative translators
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model hy-mt3-1.8b translategemma-4b opus

# Add the alternative reply models
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model qwen3.5-4b qwen3.5-9b qwen3-vl-8b gpt-oss-20b
```

To download one model, pass just its installer ID. A command with explicit IDs installs only those groups. Keep `whisper-turbo` installed for `whisper-turbo-german` and `moonshine-de`, because the app uses the base Whisper model for microphone speech with those options. Keep `hy-mt3-1.8b` installed with `opus` to translate your own phrases from Russian to German. The standalone `runtime` group installs the pinned llama.cpp build.

```powershell
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model qwen3.5-9b
.\.venv\Scripts\python.exe .\tools\prepare_models.py --help
```

## Model catalog

Sizes show approximate decimal GB for the main weight files in the catalog. Smaller config and tokenizer files are downloaded automatically. The source URLs, revisions, filenames and hashes are in [`tools/model_assets.toml`](../tools/model_assets.toml).

| Task | Full model name | Installer ID | Weights |
|---|---|---|---:|
| German captions | **OpenAI Whisper large-v3-turbo** (default) | `whisper-turbo` | 1.62 GB |
| German captions | primeline Whisper large-v3-turbo-german | `whisper-turbo-german` | 1.62 GB |
| German captions | OpenAI Whisper large-v3 | `whisper-large-v3` | 3.09 GB |
| German captions | Moonshine Small Streaming German | `moonshine-de` | 0.12 GB |
| German → Russian | **Tencent Hy-MT3-7B** (default) | `hy-mt3-7b` | 5.15 GB |
| German → Russian | Tencent Hy-MT3-1.8B (included in default setup) | `hy-mt3-1.8b` | 1.35 GB |
| German → Russian | Google TranslateGemma 4B IT | `translategemma-4b` | 2.49 GB |
| German → Russian | Helsinki-NLP OPUS-MT tc-big-de-zle | `opus` | 0.37 GB |
| Reply suggestions | **Qwen3-4B** (default) | `qwen3-4b` | 2.50 GB |
| Reply suggestions | Qwen3.5-4B | `qwen3.5-4b` | 2.74 GB |
| Reply suggestions | Qwen3.5-9B | `qwen3.5-9b` | 5.68 GB |
| Reply suggestions | Qwen3-VL-8B-Instruct | `qwen3-vl-8b` | 5.03 GB |
| Reply suggestions | OpenAI gpt-oss-20b | `gpt-oss-20b` | 12.11 GB |

## Switch models in the app

1. Open **Настройки** (Settings). The menus show the models found on disk when the app started.
2. Select your German caption and Russian translation models between calls. Click **Применить модели** (Apply models) and wait for them to load.
3. Use **Модель подсказок** (Reply model) to switch replies. It can be changed during a call. Successful choices are saved for the next launch.

You can override the reply model for a single launch. Use the exact name from `--help`. For OpenAI gpt-oss-20b, the command-line value is `gpt-oss-20b`.

```powershell
.\.venv\Scripts\python.exe -m translatephone --reply-model Qwen3.5-9B
.\.venv\Scripts\python.exe -m translatephone --help
```

## Recover from a failed download or load

1. Run the same preparation command again. Verified files are reused and large downloads can continue from partial files. A file that fails checksum verification is downloaded again on the next run.
2. If a model is missing from Settings, close and reopen TranslatePhone. Check that the installer completed for its group and for the base model where required.
3. If loading fails, start `.\.venv\Scripts\python.exe -X utf8 -m translatephone` to see the error in PowerShell. If GPU memory is full, close other inference apps and switch back to the default reply model. If the launcher was never built, run the setup script again.

The verified weights go into `models\`. The runtime and its downloaded archives go into `runtime\`. Keep both next to the source files and launcher for local use. A GitHub release or checkout can contain the downloader and catalog without bundling any model weights.
