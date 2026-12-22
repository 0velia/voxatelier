# Notices

voxatelier is based on **VoiceStudio by debpalash**
(https://github.com/debpalash/VoiceStudio), and was started from the fork at
https://github.com/0velia/VoiceStudio. It is a Rust rebuild of parts of it, changed
from the original, and is licensed under the GNU Affero General Public License v3.0
or later (see `LICENSE`), like VoiceStudio itself. The paid Pro and Cloud features
are not included. voxatelier is not an official VoiceStudio app, and its icon is an
original design. Its source code is at https://github.com/0velia/voxatelier.

## Speech

- **OmniVoice** (https://github.com/k2-fsa/OmniVoice), code under Apache-2.0,
  Copyright 2026 Xiaomi Corp. `crates/vs-omnivoice` and `crates/vs-text` port its
  model, text processing, language table, voice-design rules and duration estimate.
- **omnivoice.cpp** (https://github.com/ServeurpersoCom/omnivoice.cpp), MIT, used as
  the reference for the inference pipeline. See `LICENSE-omnivoice.cpp-MIT`.
- **VoxCPM2** by OpenBMB (https://github.com/OpenBMB/VoxCPM), Apache-2.0.
  `crates/vs-voxcpm` is a Rust port. `tools/voxcpm_ref` holds a copy of the upstream
  inference code, used only to check the port; see `tools/voxcpm_ref/LICENSE-VoxCPM`.

## Music

- **ACE-Step 1.5** by ACE Studio and StepFun, MIT, Copyright (c) 2026 ACEStep.
  `crates/vs-music` is a Rust port. `tools/acestep_ref` holds a copy of parts of its
  Python code, used only for the checks; see `tools/acestep_ref/LICENSE-ACE-Step`.
  ComfyUI's way of running the model was used as a second reference for its
  behaviour.

## Sound effects

- **MOSS-SoundEffect v2** by OpenMOSS / MOSI.AI
  (https://github.com/OpenMOSS/MOSS-TTS), Apache-2.0. `crates/vs-sfx` is a Rust port.
  `tools/moss_sfx_ref` holds a copy of its Python code without the training scripts,
  used only for the checks; see `tools/moss_sfx_ref/LICENSE-MOSS-TTS`.

## Transcripts

- **Whisper** by OpenAI (https://github.com/openai/whisper), MIT, Copyright (c) 2022
  OpenAI. `crates/vs-whisper` is written in Rust after the version in Hugging Face
  transformers (Apache-2.0), which is also used to check it.

## Audio code

Parts of the audio code follow the behaviour of torchaudio (resampling), pydub
(silence trimming), and Hugging Face transformers and diffusers (audio codecs).

## Models

Model weights are not part of this repository or of the app. When the user asks for
it, the app downloads them from their official pages on Hugging Face:

- VoxCPM2 (openbmb/VoxCPM2): Apache-2.0
- ACE-Step 1.5 (ACE-Step/Ace-Step1.5): MIT
- Whisper large-v3-turbo (openai/whisper-large-v3-turbo): MIT
- MOSS-SoundEffect v2 (OpenMOSS-Team/MOSS-SoundEffect-v2.0): Apache-2.0
- OmniVoice (k2-fsa/OmniVoice): CC-BY-NC, for non-commercial use only. Its audio
  tokenizer is under the Boson Higgs Audio 2 Community License, which is downloaded
  with it (`audio_tokenizer/LICENSE`).

Built with Higgs Materials licensed from Boson AI USA, Inc., Copyright Boson AI USA,
Inc., All Rights Reserved and Meta Llama 3 licensed under the Meta Llama 3 Community
License, Copyright Meta Platforms, Inc., All Rights Reserved.

## Inter font

The app includes the Inter typeface (`crates/vs-app/assets`), (c) The Inter Project
Authors, under the SIL Open Font License 1.1 (see
`crates/vs-app/assets/Inter-LICENSE.txt`).
