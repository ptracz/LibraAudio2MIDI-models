# Libra Audio to MIDI — separation model artifacts (ONNX)

ONNX conversions of the **Open-Unmix (UMX)** source-separation weights,
downloaded by the [Libra Audio to MIDI](https://github.com/ptracz/LibraAudio2MIDI)
desktop app for source separation in its high-quality mode.

These are **derivative artifacts**: the upstream deposits provide PyTorch
`.pth` checkpoints, while the app runs them with `onnxruntime-node`, which
requires ONNX graphs. The conversion tooling lives in the app repository under
`scripts/models/` (see `scripts/models/README.md` there). This repository
hosts the binaries as GitHub Releases; the app pins every file by size and
sha256 and re-verifies each download before use.

## What is here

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

## Provenance (original weights)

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

## Derivation

Converted 2026-12-24 from the verified deposits with
`scripts/models/convert_umx_onnx.py` (app repository), torch 2.16.0+cpu /
onnx 1.24.0 / onnxruntime 1.32.0, upstream model code pinned at
`fb672c9584997c2b05e148eeaa65b4c23ed4693b`. Numerical parity against the
PyTorch models was validated at two frame counts (max abs diff ≤ 4.1e-06),
plus an end-to-end separation contract check (round-trip error ~2.4e-07,
zero-input → zero-output, pairwise-distinct stems, band-energy sanity). Full
tables: `scripts/models/README.md` in the app repository.

## Licenses of these files

The conversions are derivatives of the deposits and carry **the same licenses
as the originals**:

- `umxhq-*.onnx` — **MIT**, per `LICENSE-MIT.txt`.
- `umxl-*.onnx` — **CC BY-NC-SA 4.0**, per `LICENSE-CC-BY-NC-SA-4.0.txt`:
  attribution and share-alike apply, and use is **non-commercial only**. The
  consuming app is a private, non-commercial tool, and its in-app consent
  dialog states the licensing before any download starts.

This is an unofficial redistribution for interoperability; it is not
affiliated with or endorsed by Inria or the SIGSEP community.

## Integrity

[`SHA256SUMS.txt`](SHA256SUMS.txt) lists the sha256 hash and size of every
file. The app's manifest pins the same hashes and verifies every download
(streaming sha256 + exact size) before publishing it into its cache — a
mismatched or truncated file is never used.

Verify locally:

```bash
sha256sum umxhq-vocals.onnx        # Linux/macOS
certutil -hashfile umxhq-vocals.onnx SHA256   # Windows
```