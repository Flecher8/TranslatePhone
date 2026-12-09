# Use TranslatePhone

[Back to the README](../README.md) · [Install and select models](models.md)

The steps below include the Russian labels shown in the app.

## 1. Start with a demo

1. Open `TranslatePhone.exe` from the project directory. Keep the executable alongside `.venv`, `models`, and `runtime`. You can make a desktop shortcut.
2. Wait for **Модели готовы к переводу** (Models ready). Click **Пробный диалог** (Demo dialogue). The bundled demo is generated with a German Windows text-to-speech voice during setup.
3. If the demo button is absent, click **Аудиофайл…** (Audio file) and select a German WAV, MP3, OGG, FLAC, M4A, MP4, or MKV file. Use a short recording first. The phone and Bluetooth are optional in audio-file mode.
4. Read the German caption and the Russian translation below it. Click **Открыть запись** (Open transcript) when the session is finished.

## 2. Connect your Android phone

1. Turn on Bluetooth on the PC and phone. Open **Phone Link** (**Связь с телефоном**) on Windows and **Link to Windows** (**Связь с Windows**) on Android. Follow the pairing prompts and check that the Bluetooth PIN matches on both devices.
2. In Windows Phone Link, open **Calls** (**Вызовы**) and complete the setup. When Windows or Android asks for permission to handle calls, review the prompt for that device. [Microsoft’s call setup guide](https://support.microsoft.com/en-us/windows/apps/phonelink/setting-up-calls-in-the-phone-link)
3. Connect the USB headset. Make a short Phone Link call to confirm you can hear the other person through it and they can hear you through its microphone.

## 3. Translate a call

1. In TranslatePhone, open **Настройки → Настройки звука и архива…** (Settings → Audio and archive settings). For **Голос собеседника** (Other speaker), select the headset output marked **[Loopback]**. For **Мой микрофон** (My microphone), choose the USB microphone if you want to transcribe your side. The **Выключен** (Off) choice disables transcription of your side. Phone Link still controls the call microphone.
2. Click **Новый чат** (New chat). You can fill in **Предыстория…** (Background) before the call. For instance, put your current language level in **Что известно** (Known facts), your goal in **Чего я хочу** (What I want), and your questions in **Что нужно спросить** (What to ask). Under **Инструкции** (Instructions), you can ask for short, polite replies using `Sie`.
3. Accept or dial the call in **Phone Link** and make sure its audio is on the PC. In TranslatePhone, click **Начать перевод** (Start translation).
4. Read the German and Russian lines as they update. The end of an in-progress translation may change. After a pause, reply suggestions appear one by one in German with their Russian meanings. You can read a suggestion aloud once you understand it.
5. End the call in Phone Link. Click **Завершить** (Finish) in TranslatePhone and wait for the transcript to save.

| To change… | Where to go |
|---|---|
| How long a pause keeps speech in the same card | **Настройки → Пауза перед новой репликой**. Default is 3 seconds. Captions and translation can appear during speech. |
| Whether to generate replies | **Настройки звука и архива… → Предлагать ответы после паузы**. |
| Which local models are active | **Настройки**. See [Switch models](models.md#switch-models-in-the-app). |

## 4. Say your own phrase in German

Open **Моя фраза** (My phrase) during translation. Type your sentence in Russian and click **Перевести на немецкий** (Translate to German).

To dictate it during a Phone Link call on the PC, hold **Удерживать и говорить** (Hold to speak). Wait for **Говорите** (Speak) before talking. The app attempts to mute the call microphone and uses the headset microphone locally to transcribe your phrase. When you release the button, the app attempts to restore the previous mute state while preparing the translation. A microphone already muted before dictation stays muted. Use a test call to confirm that the other person hears silence during dictation and hears you again after release if the mic was originally on.

If **Говорите** never appears, expand Phone Link’s compact call window and confirm the call is on the PC. You can also type the phrase. If the app reports a restoration problem, check the microphone icon before speaking. [Microsoft’s call controls and mute button](https://support.microsoft.com/en-us/windows/apps/make-and-receive-phone-calls-from-your-pc)

## 5. Find or remove a saved transcript

- Select a chat on the left. To add another call to the same topic, click **Продолжить диалог** (Continue chat). The background stays available.
- Click **Открыть папку записей** (Open recordings folder) to find the exported Markdown transcripts. The default archive folder is **Documents → TranslatePhone**. It also contains `history.sqlite3`, the local database used by the app.
- Right-click a chat to **Переименовать** (Rename) or **Удалить** (Delete). Deleting a chat removes it from the in-app history. To remove an exported copy as well, delete its Markdown file separately in the archive folder.
- Before sharing source code, leave the archive outside the checkout and keep personal transcripts and recordings local.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Sound works in Phone Link but captions stay empty | In TranslatePhone, select the same headset output with **[Loopback]**, then restart the translation session. Look at the audio meter while the other person speaks. |
| Music or videos show up in the captions | Loopback hears all audio played on the selected output. Pause other apps or route them to a different output. |
| Phone Link calls disappear or disconnect | Between calls, check Bluetooth on the PC and Android device. Switch it off and on again if needed, then check **Calls** in Phone Link. |
| The demo button is missing | Use **Аудиофайл…**. To generate the demo, install an enabled German (Germany) Windows desktop voice compatible with `System.Speech`, then run `powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\make_samples.ps1`. |
| The launcher closes or a model does not load | Start `.\.venv\Scripts\python.exe -X utf8 -m translatephone` from PowerShell to see the error. Check [model installation and troubleshooting](models.md). |
