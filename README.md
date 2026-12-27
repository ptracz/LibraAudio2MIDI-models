# Libra Audio to MIDI — model artifacts (ONNX)

ONNX model binaries downloaded by the
[Libra Audio to MIDI](https://github.com/ptracz/LibraAudio2MIDI) desktop app:

| Release | Preset | Purpose | License of these files |
|---|---|---|---|
| `umx-onnx-v1.0.0` | `umxhq`, `umxl` | source separation (high-quality mode) | MIT / CC BY-NC-SA 4.0 (as upstream) |
| `clap-onnx-v1.0.0` | `clap` | zero-shot instrument-role classification of stems | Apache-2.0 (as upstream) |
| `htdemucs-onnx-v1.0.0` | `htdemucs_6s` | six-stem source separation (drums, bass, other, vocals, guitar, piano) | **research-only** (Meta AI Research weights — see its section below) |

These are **derivative artifacts**. The UMX binaries are ONNX conversions of
upstream PyTorch `.pth` checkpoints, produced by the tooling in the app
repository under `scripts/models/` (see `scripts/models/README.md` there).
The CLAP and htdemucs binaries are verbatim copies of third-party ONNX
exports — no local conversion was performed (see their sections below). This
repository hosts the binaries as GitHub Releases; the app pins every file by
size and sha256 and re-verifies each download before use.

## Separation models (UMX)

### What is here

| Preset | Files | Total | License of these files |
|---|---|---|---|
| `umxhq` (quality option) | `umxhq-{vocals,drums,bass,other}.onnx` (4 × 35,726,556 B) | ~143 MB | MIT (as upstream) |
| `umxl` (light option, **non-commercial**) | `umxl-{vocals,drums,bass,other}.onnx` (4 × 113,179,881 B) | ~453 MB | CC BY-NC-SA 4.0 (as upstream) |

Each model estimates the magnitude spectrogram of one source (vocals / drums /
bass / other) from the mixture's magnitude spectrogram:

- input `mix_mag`: float32 `(1, 2, 2049, T)` — mixture magnitude per channel
- output `est_mag`: float32 `(1, 2, 2049, T)` — estimated source magnitude
- STFT contract: n_fft 4096, hop 1024, periodic Hann window, centered,
  `normalized=False`, 44.1 kHz; ONNX opset 17, single file, dynamic frame axis

### Provenance (original weights)

Upstream project: **Open-Unmix-Pytorch** — Fabian-Robert Stöter and Antoine
Liutkus (Univ. Grenoble Alpes, Inria), SIGSEP community.
<https://github.com/sigsep/open-unmix-pytorch>

- **UMX-HQ** — Zenodo record [3370489](https://zenodo.org/records/3370489),
  v1.0.1 (2019-08-14), license **MIT**. Full text: [`LICENSE-MIT.txt`](LICENSE-MIT.txt)
  ("Copyright (c) 2019 Inria (Fabian-Robert Stöter, Antoine Liutkus)").
- **UMX-L** — Zenodo record [5069601](https://zenodo.org/records/5069601),
  v1.0.0 (2021-07-05), license **CC BY-NC-SA 4.0**
  (<https://creativecommons.org/licenses/by-nc-sa/4.0/>). Full text:
  [`LICENSE-CC-BY-NC-SA-4.0.txt`](LICENSE-CC-BY-NC-SA-4.0.txt).

The `.pth` source files were MD5-verified against the hashes documented in the
app repository's `scripts/models/README.md` before conversion.

### Derivation

Converted 2026-12-24 from the verified deposits with
`scripts/models/convert_umx_onnx.py` (app repository), torch 2.16.0+cpu /
onnx 1.24.0 / onnxruntime 1.32.0, upstream model code pinned at
`fb672c9584997c2b05e148eeaa65b4c23ed4693b`. Numerical parity against the
PyTorch models was validated at two frame counts (max abs diff ≤ 4.1e-06),
plus an end-to-end separation contract check (round-trip error ~2.4e-07,
zero-input → zero-output, pairwise-distinct stems, band-energy sanity). Full
tables: `scripts/models/README.md` in the app repository.

## CLAP audio encoder (role refinement)

### What is here

| Preset | File | Size | License of this file |
|---|---|---|---|
| `clap` | `audio_model_quantized.onnx` | 34,301,667 B (~34 MB) | Apache-2.0 (as upstream) |

The app's high-quality mode uses this encoder for zero-shot classification of
the instrument role of separated stems (vocals / drums / bass / guitar /
piano / strings / synth): each stem window is embedded by the audio encoder
and compared against per-role text-prompt embeddings that were precomputed
offline. This refines the heuristic classifier for ambiguous stems; a stem
whose best role scores below a confidence floor keeps its heuristic role.

Model contract (as consumed by the app):

- input `input_features`: float32 `(1, 1, 1001, 64)` — log-mel spectrogram of
  a 10 s / 48 kHz window: 64 mel bins spanning 50 Hz–14 kHz, hop 480,
  n_fft 1024, periodic Hann window, 10·log10 magnitude with a −100 dB floor.
  Computed in-app (`packages/engine/src/clapFrontend.ts`), reproducing CLAP's
  `ClapFeatureExtractor` (numerically validated against the transformers.js
  implementation, max abs diff ~7.6e-6).
- output `audio_embeds`: float32 `(1, 512)` — audio embedding, **not**
  L2-normalized in the graph; the app normalizes at runtime.

### Provenance

- Original model: **CLAP** — `laion/clap-htsat-unfused` (LAION AI), the
  HTS-AT audio tower + ROBERTa text tower variant, license **Apache-2.0**:
  <https://huggingface.co/laion/clap-htsat-unfused>
- ONNX conversion: **Xenova/clap-htsat-unfused** (transformers.js community
  port), file `onnx/audio_model_quantized.onnx`:
  <https://huggingface.co/Xenova/clap-htsat-unfused/resolve/main/onnx/audio_model_quantized.onnx>
- Downloaded verbatim on 2026-12-26 — no local re-conversion,
  re-quantization or patching. The shipped bytes are Xenova's quantized
  artifact unmodified; the sha256 below pins exactly what was downloaded.

The ~500 MB text encoder is deliberately **not** shipped: the app scores
stems against prompt embeddings computed offline from the same upstream text
tower (app repository: `scripts/models/generate-clap-prompt-bank.mjs`,
template `"This is a sound of {}."`, 7 roles / 16 prompts), bundled as a
generated TypeScript file with a provenance header.

## htdemucs 6s separation (six stems)

### What is here

| Preset | File | Size | Terms of these weights |
|---|---|---|---|
| `htdemucs_6s` | `htdemucs_6s.onnx` | 114,562,080 B (~110 MB) | **research-only** (no open license — see below) |

One waveform-to-waveform graph producing all six stems (drums, bass, other,
vocals, guitar, piano) of a 44.1 kHz mix:

- input `input`: float32 `(1, 2, 343980)` — the audio window, **channel-major**
  (all L, then all R), fixed 7.8 s window
- input `x`: float32 `(1, 4, 2048, 336)` — the mix spectrogram in demucs
  `_spec` convention (n_fft 4096, hop 1024, periodic Hann, `normalized=True`
  → ÷64 domain, Nyquist bin dropped, cac planes), computed in-app
  (`packages/engine/src/demucsSpec.ts`)
- output `output`: float32 `(1, 6, 4, 2048, 336)` — internal per-stem
  spectrograms; output `add_67`: float32 `(1, 6, 2, 343980)` — per-stem
  time-domain branch. Each stem = `add_67` + inverse STFT of `output`
  (computed in-app); longer files are processed in overlapping windows.

### Provenance

- Original model: **htdemucs_6s** — Hybrid Transformer demucs v4 six-stem bag,
  Meta AI Research. Upstream code (MIT):
  <https://github.com/facebookresearch/demucs>
- The **weights are not covered by the upstream MIT license.** Maintainer
  statement ([facebookresearch/demucs issue #327](https://github.com/facebookresearch/demucs/issues/327)):
  *"The model weights are not covered by the MIT license, and are provided
  only for scientific purposes."* No open-source license has ever been
  granted for them.
- ONNX export: **Kani95/htdemucs-6s-ort** (Hugging Face), file
  `htdemucs_6s.onnx`, opset 18:
  <https://huggingface.co/Kani95/htdemucs-6s-ort>
  The export repo's own card is marked Apache-2.0, but an export cannot grant
  rights to weights the upstream never licensed — the research-only terms of
  the underlying Meta weights govern this file.
- Downloaded 2026-12-26 and verified byte-identical to the sha256 below. The
  app validated its stems end-to-end against the official demucs 4.1.0
  reference output (max abs diff 4.7e-5).

### License warning

Use of these weights is restricted to **scientific/research purposes**. The
consuming app is a private, non-commercial tool, and its consent dialog shows
this warning before any download starts. Any commercial use would require a
separate license from Meta — none exists publicly.

## Licenses of these files

The artifacts are derivatives (UMX) or verbatim copies (CLAP, htdemucs) and
carry **the same terms as the originals**:

- `umxhq-*.onnx` — **MIT**, per `LICENSE-MIT.txt`.
- `umxl-*.onnx` — **CC BY-NC-SA 4.0**, per `LICENSE-CC-BY-NC-SA-4.0.txt`:
  attribution and share-alike apply, and use is **non-commercial only**. The
  consuming app is a private, non-commercial tool, and its in-app consent
  dialog states the licensing before any download starts.
- `audio_model_quantized.onnx` — **Apache-2.0**, per
  [`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt).
- `htdemucs_6s.onnx` — **research-only, no open license** (Meta AI Research
  weights; see the section above). There is no license text to attach because
  no license was granted; the warning above and the app's consent dialog are
  the governing terms.

This is an unofficial redistribution for interoperability; it is not
affiliated with or endorsed by Inria, the SIGSEP community, LAION AI,
Meta AI Research or Hugging Face.

## Integrity

[`SHA256SUMS.txt`](SHA256SUMS.txt) lists the sha256 hash of every file. The
app's manifest pins the same hashes and verifies every download (streaming
sha256 + exact size) before publishing it into its cache — a mismatched or
truncated file is never used.

Verify locally:

```bash
sha256sum umxhq-vocals.onnx audio_model_quantized.onnx   # Linux/macOS
certutil -hashfile audio_model_quantized.onnx SHA256      # Windows
```