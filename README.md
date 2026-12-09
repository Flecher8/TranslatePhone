# TranslatePhone

**Read German phone calls in Russian while the other person is still speaking.**

TranslatePhone is a Windows 11 desktop app that shows German captions, a Russian translation, and up to three short German reply suggestions with their Russian meanings. Phone Link handles the call over Bluetooth. TranslatePhone listens to the PC’s audio and runs its speech and language models locally. You choose and speak your own reply.

| Guide | What it covers |
|---|---|
| [User guide](docs/usage.md) | Set up Phone Link, run a test, translate a call, and find saved transcripts. |
| [Model setup](docs/models.md) | Install the defaults, download all 13 model options, or choose individual models. |

## What it does

- **Live captions and translation.** German text appears during speech. Russian text updates as a longer sentence becomes clear. Pauses shorter than the configured threshold stay in the same card.
- **Reply suggestions.** Add background, goals, questions, and instructions to each chat. Suggestions appear one at a time after a pause.
- **Your own phrase in German.** Type a Russian sentence or hold to dictate privately during a call through Phone Link.
- **Local history.** Reopen, continue, rename, or delete a chat. Each finished session can be read as a separate Markdown transcript.

## Quick start

Use **Windows 11 x64**, **Python 3.13 x64**, and a compatible **NVIDIA CUDA driver** for the supplied installation. Setup uses the Windows .NET Framework compiler to build the launcher. Allow about **15–20 GB** of free disk space for the default setup. Once installed, the models work locally and require no API key.

Open PowerShell in this repository and run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\setup.ps1
.\TranslatePhone.exe
```

In the current Russian interface, select **Пробный диалог** (Demo dialogue) after the models are ready. If the demo is unavailable, choose **Аудиофайл…** (Audio file) and select a German recording. For a live call, pair your Android phone with Phone Link and choose **Начать перевод** (Start translation) after taking the call on the PC. [Microsoft’s Phone Link setup](https://support.microsoft.com/en-us/windows/apps/phonelink/setting-up-calls-in-the-phone-link)

### Download every available model

For a fresh installation, add `-AllModels` to setup. For an existing installation, run the second command on its own. Allow about **55–60 GB** of free disk space for the full setup.

```powershell
# Fresh installation with every model
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\setup.ps1 -AllModels

# Add every model to an existing installation
.\.venv\Scripts\python.exe .\tools\prepare_models.py --model all
```

The default stack is **OpenAI Whisper large-v3-turbo** for captions, **Tencent Hy-MT3-7B** for translation, and **Qwen3-4B** for replies. The installer also downloads **Tencent Hy-MT3-1.8B**. See the [full catalog and model selection commands](docs/models.md).

## Run the tests

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The test suite can run with the app dependencies installed, without model weights or a connected phone.

## Project layout

| Path | Contents |
|---|---|
| [`translatephone/`](translatephone) | Desktop interface, audio capture, local inference, and chat storage |
| [`tools/`](tools) | Setup, the pinned model catalog, and benchmarking tools |
| [`tests/`](tests) | Automated tests for the interface, audio pipeline, model selection, and archive |
| [`docs/`](docs) | Usage and model installation guides |

Audio stays in memory. Transcripts and chat history are stored in the archive folder, which defaults to **Documents → TranslatePhone**. The model weights, runtime binaries, and user archive are kept outside the published source tree.
