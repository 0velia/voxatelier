# Development notes

## Names

The app's name, its data folder names and its links are in
`crates/vs-app/src/brand.rs`; both build scripts read the name from there. The
program's file name is in `crates/vs-app/Cargo.toml`. Crate names start with `vs-`
and environment variables with `VSRS_`.

- `VSRS_DATA_DIR`: where voices, books, sounds and settings are kept.
- `VSRS_MODELS_DIR`: where models are looked for first and downloaded to.

`tools/make_icon.py` draws the icon. `tools/make_model_manifest.py` writes the list
of files that the app downloads, with pinned versions and checksums.

## Layout

- `crates/vs-device` - picks CUDA, Metal or the CPU, in one place, and holds the
  Metal helpers (weight loading, transposed convolution, giving memory back).
- `crates/vs-app` - the desktop app (egui).
- `crates/vs-book` - book import: EPUB (spine, table of contents, split chapters),
  Word, PDF and plain text (UTF-8/16, Windows-1252), chapter-heading detection
  (Bab/Chapter/Prolog/Epilog/第…章), scene breaks, long-paragraph splitting.
  `cargo run -p vs-book --example dump_book -- book.epub` shows how a book is split.
- `crates/vs-sfx` - MOSS-SoundEffect v2 on candle: Qwen3 text encoder (`qwen.rs`),
  the Wan-style audio DiT (`dit.rs`), the DAC VAE decoder (`vae.rs`), the
  flow-matching sampler with guidance (`lib.rs`).
- `crates/vs-voxcpm` - VoxCPM2 on candle: the MiniCPM-4 transformer (`minicpm.rs`),
  local encoder, local DiT and the patch-by-patch generation loop (`model.rs`),
  AudioVAE V2 (`vae.rs`), the SentencePiece-style tokenizer (`tokenizer.rs`) and
  the `TtsEngine` implementation (`lib.rs`).
- `crates/vs-engine` - the `TtsEngine` trait and shared types every engine implements.
- `crates/vs-omnivoice` - the OmniVoice model on candle: Qwen3 backbone with audio
  embeddings/heads (`lm.rs`), masked decoding (`maskgit.rs`), Higgs audio codec decoder and encoder (`codec.rs`),
  HuBERT (`hubert.rs`), reference preparation for cloning (`reference.rs`),
  the `TtsEngine` implementation (`engine.rs`),
  chunk planning and `synthesize` (`lib.rs`).
- `crates/vs-audio` - reading MP3/WAV/FLAC/OGG/M4A, WAV writing, torchaudio-compatible
  resampling, pydub-compatible silence trimming.
- `crates/vs-text` - tokenizer (Qwen byte-level BPE), language lookup, voice-design
  keywords, duration estimate, sentence chunking, `[pause]` markers, prompt tokens.
- `tools/` - scripts that generate the language table and the golden test data
  from the Python reference.
- `crates/vs-music` - ACE-Step 1.5 on candle: text encoder, planner, music model and
  audio decoder.
- `crates/vs-whisper` - Whisper on candle, which writes the transcript of a recording:
  the sound picture it listens to (`mel.rs`), encoder and decoder (`model.rs`), picking
  the words (`lib.rs`).
- `crates/vs-download` - the model downloader and its list of files.

## Tests

```
cargo test
```

On a Mac, `cargo test --workspace --features vs-app/metal` (add each crate's own
`metal`) also compares every operation and small random models on the GPU with
the CPU.

The tokenizer test compares against OmniVoice's real `tokenizer.json`. Point
`VS_TOKENIZER` at it, for example in PowerShell:

```
$env:VS_TOKENIZER = "C:\models\OmniVoice\tokenizer.json"
cargo test
```

Try the tokenizer on your own text:

```
cargo run --release -p vs-text --example tokenize -- $env:VS_TOKENIZER "Halo, apa kabar?"
```

## Checking against the Python reference

The scripts in `tools/` run the original Python models and record their results.
Run them with a Python that has what the original
[VoiceStudio](https://github.com/debpalash/VoiceStudio) installs. They look for
models in `VSRS_MODELS_DIR`, or in a `models` folder beside this project; `--model`
overrides it.

## Checking OmniVoice

1. Record reference outputs with VoiceStudio's Python (greedy, no randomness).
   The model is found in VoiceStudio's cache automatically:

```
python tools\dump_omnivoice_reference.py --clone-demo
```

2. Compare the Rust model, using the model folder the script printed at the end:

```
cargo run --release -p vs-omnivoice --example check_reference -- "<model folder>" reference
```

It prints, per case, whether the prompt tokens are identical, how close the
first-step logits are, and how many of the final audio codes match.

## Checking the audio codec

```
python tools\dump_codec_reference.py
cargo run --release -p vs-omnivoice --example check_codec -- "<model folder>" reference
```

## Speaking from the command line

```
cargo run --release -p vs-omnivoice --example speak -- "<model folder>" "Halo semuanya, selamat datang." --lang Indonesian --out halo.wav
```

Add `--voice "female, young adult"` for voice design, or clone a voice with
`--ref my_voice.mp3 --ref-text "exact words spoken in the clip"`.

## Checking voice cloning

```
python tools\dump_clone_reference.py
cargo run --release -p vs-omnivoice --example check_clone -- "<model folder>" reference
```

## Checking the sound effect model

Download the model in the app first (11 GB), or put it in `models\MOSS-SoundEffect-v2.0`.
Once, install the few extra Python packages the reference needs into
`tools\pydeps` (VoiceStudio's own packages are not touched):

```
python -m pip install --no-deps --target tools\pydeps diffusers einops ftfy wcwidth importlib_metadata zipp
python tools\dump_sfx_reference.py
powershell -ExecutionPolicy Bypass -File build-gpu.ps1 -CheckSfx
```

The check compares tokens, prompt features, the first denoising step, the VAE
and a whole short run, and writes `reference\sfx\rust.wav` next to
`reference\sfx\reference.wav`.

## Checking VoxCPM2

Download the model in the app (about 5 GB), then run the
official code once on one of your recordings and compare:

```
python tools\dump_voxcpm_reference.py --ref path\to\voice.wav --ref-text "its exact transcript"
powershell -ExecutionPolicy Bypass -File build-gpu.ps1 -CheckVoxcpm
```

The check compares tokens, the VAE encoder and decoder, the prompt layout, the
local encoder, both language models and one DiT step, and writes
`reference\voxcpm\rust.wav` next to `reference\voxcpm\reference.wav`.
