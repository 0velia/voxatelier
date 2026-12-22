# voxatelier

A desktop app that narrates books in your own voice, on your own computer. It
clones a voice from a short recording, reads whole books aloud, and makes sound
effects and music to go with them. After the models are downloaded it works
offline: nothing you type or record leaves your computer.

voxatelier is based on [VoiceStudio by debpalash](https://github.com/debpalash/VoiceStudio),
rebuilt in Rust without its paid Pro and Cloud features. It is not an official
VoiceStudio app.

Only clone a voice that is yours, or whose owner has agreed to it.

## What you need

- **Mac**: Apple silicon and macOS 15 or later. Tested with 16 GB of memory.
- **Windows**: an NVIDIA graphics card. Tested with 12 GB of graphics memory. It
  also runs without one, but very slowly.
- Free space for the models you want (see [Models](#models)).

## Install

If the [Releases page](https://github.com/0velia/voxatelier/releases) has a download for your system, use that.
Otherwise [build it yourself](#build-it-yourself).

**Mac.** Open the `.dmg` file and drag voxatelier onto Applications. The app has not
been checked by Apple, so macOS stops it the first time you open it. If you trust
where you got it from, open System Settings > Privacy & Security, scroll down,
click **Open Anyway**, then **Open**
([Apple's explanation](https://support.apple.com/102445)).

**Windows.** Unzip it anywhere and start `voxatelier.exe`. Windows may warn about an
unknown publisher; choose **More info**, then **Run anyway**.

Then open **Settings** in the app and download a speech model.

## Models

The models are not part of the app. Settings has a **Download** button for each,
which fetches it from its official page on Hugging Face. You choose the folder.
Downloads can be paused, continue after an interruption or a restart, and are
checked when they arrive. Download only what you need:

| For | Model | Size | Licence |
|---|---|---|---|
| Speech in 30 languages, including Indonesian; the most natural | [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 5.0 GB | Apache 2.0 |
| Speech in over 600 languages; faster | [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | 3.3 GB | CC-BY-NC, **non-commercial use only**; audio tokenizer: Boson Higgs Audio 2 Community License |
| Transcripts written for you when you add a voice (optional) | [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 1.6 GB | MIT |
| Music | [ACE-Step 1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) | 10.0 GB | MIT |
| Sound effects | [MOSS-SoundEffect v2](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) | 11.2 GB | Apache 2.0 |

Already have a model? **Browse…** uses the folder you pick, and **Find
automatically** looks in the usual places. Models load when you press Generate,
one at a time.

## What it does

- **Studio**: type text, pick the language (all 646, searchable) and a voice -
  one of your saved voices, a described voice, or automatic - then Generate.
  Play the result or save it as WAV.
- **Audiobook**: import an EPUB, PDF, Word (.docx) or text file. It is split
  into chapters and paragraphs (long paragraphs are cut at sentence ends, scene
  breaks like `* * *` become pauses). Every paragraph gets its own take: play
  it, redo it, edit its text, or play the chapter from any paragraph. Set the
  narrator voice, language, speed and the pauses between paragraphs, after
  chapter titles and at scene breaks. The pronunciation list rewrites names
  before they are spoken (for example `Shiro-kun → Siro kun`); takes made
  before a change are marked for redo. Export a chapter, or every chapter, as
  WAV files. Book projects and their takes are kept in
  the data folder. Scanned PDFs (pictures of pages) have no
  text to import; run OCR on them first.
- **Sound effects**: describe a sound in English ("heavy rain on a tin roof"),
  pick a length (up to 30 s) and quality, and generate it with
  MOSS-SoundEffect v2. Every sound is kept in a searchable library; play it,
  rename it, save it as WAV or add it to the composer.
- **Music**: describe a song, write the lyrics or choose instrumental, set the
  length, and generate it with ACE-Step 1.5.
- **Composer**: a multitrack timeline for narration, effects and music. Add
  audio from your sound library, the latest Studio take, audiobook chapters or
  any file; drag clips (also between tracks), trim their edges, split at the
  playhead, set volume and fades, mute or solo tracks, undo/redo, and export
  the mix as a 48 kHz WAV. Space plays, S splits, Delete removes, Ctrl+Z/Y
  undo/redo, Ctrl+wheel zooms.
- **Voices**: add a recording of yourself with its exact transcript, which
  Whisper can write for you. It is
  prepared once (about 5 seconds) and reused.
- **Settings**: choose the speech engine, download models, and see where your data
  is kept.

VoxCPM2 clones best with an exact transcript of the recording. Without one it
clones from the sound alone.

## Where your files are

Voices, books, sounds and settings are kept in `%APPDATA%\voxatelier` on Windows
and `~/Library/Application Support/voxatelier` on a Mac. Settings shows the
folder. If you used this app under its old name, its data stays where it was and
is still used.

On a Mac you can keep everything on another drive: make a folder called
`voxatelier-data` beside the app. Models then go in `models`, also beside it.

## Build it yourself

You need [Rust](https://rustup.rs) 1.82 or later, and the source code from
<https://github.com/0velia/voxatelier>.

**Mac**, with the Xcode Command Line Tools:

```
./build-mac.sh dmg
```

This makes an installer in `target/dmg`. (`./build-mac.sh` alone makes an app
tied to the folder above this one, where it keeps its models and data.)

**Windows**, with Visual Studio 2022's C++ tools and the CUDA 12 toolkit:

```
powershell -ExecutionPolicy Bypass -File build-gpu.ps1
```

This makes `target\release\voxatelier.exe`. The first build takes several minutes.

**Without a graphics card**: `cargo run --release -p vs-app`

How the code is organised, and how it is checked against the original models, is in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Licence and credits

voxatelier is free software under the [GNU AGPL, version 3 or later](LICENSE). If
you share it, or a changed version, you must share its source code under the same
licence. It is based on VoiceStudio by debpalash and other open projects;
[NOTICE.md](NOTICE.md) lists them all. The models have their own licences, shown
above.
