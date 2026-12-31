# Ciphertext-Domain Fragile Watermarking: Implementation and Verification

Final project for Advanced Cryptography, Feng Chia University
Author: Shu-Xuan Lin (林書璿), M1507094 (individual assignment)

- **Technical report (PDF):** [docs/M1507094_林書璿_Final_Project_Report.pdf
](docs/M1507094_林書璿_Final_Project_Report.pdf
)
- **Presentation video (5 min):** https://youtu.be/JQKcjhvem6c

## 1. Research objectives

Encrypting an image before cloud storage hides its content but does not stop an attacker from modifying the ciphertext. This project

1. implements the scheme of Qu et al., in which the cloud embeds fragile watermarks into the ciphertext without decrypting it;
2. verifies the implementation and compares the results with the published numbers;
3. examines the security of the scheme beyond the tests in the paper.

## 2. Referenced paper

L. Qu, X. Wang, J. Zhou, Y. Yuan, Y. Yang, and Y. Xin, "Ciphertext-domain fragile watermarking using Hamming codes for dual-stage tamper detection and recovery," *Journal of King Saud University – Computer and Information Sciences*, vol. 38, art. 51, 2025. https://doi.org/10.1007/s44443-025-00431-6

The full reference list is in the report. The paper itself is not redistributed here.

## 3. System architecture

```mermaid
flowchart LR
  subgraph Owner["Image owner (Key1)"]
    A[Image I] --> B[XOR + permutation]
  end
  subgraph Cloud["Cloud manager (Key2)"]
    C[Double POB compression<br/>8 bits to 5 bits] --> D[Hamming parity bits<br/>distributed groups]
    D --> E[4-bit keyed-hash tag<br/>per 2x2 block]
  end
  subgraph Receiver["Image receiver (Key1, Key2)"]
    F[Stage 1: tag check<br/>Flag1] --> G[Stage 2: syndrome check<br/>Flag2]
    G --> H[Hamming recovery<br/>and decryption]
    H --> I2[Prediction-based recovery<br/>if rho1 < rho2]
  end
  B --> C
  E -- stored in the cloud, may be tampered with --> F
```

## 4. Method and code map

Everything is in one file, `cfw.py`.

| Step | Section in the paper | Function |
|---|---|---|
| Keystream and permutation (SHAKE-256) | 4.1 | `keystream`, `permutation` |
| Encryption / decryption | 4.1 | `encrypt`, `decrypt` |
| Permutation Ordered Binary (POB) coding | 3, 4.2.1 | `_pob_rank`, `pob_compress`, `pob_decompress` |
| Distributed (7,4) Hamming parity | 4.2.2 | `_embed_parity` |
| 4-bit tag from HMAC-SHA256 | 4.2.3 | `_block_tags` |
| Two-stage detection and hybrid recovery | 4.3 | `_hamming_check`, `detect_and_recover`, `ppr` |
| Attacks, metrics, experiments | 5 | `attack_*`, `detection_rates`, `exp_*` |
| Additional security tests (not in the paper) | – | `exp_tag_blindspot`, `exp_security` |

## 5. Installation

Tested with Python 3.11.15 / NumPy 2.4.6 (macOS) and Python 3.13 / NumPy 2.5 (Linux). CPU only.

```bash
pip install -r requirements.txt
```

With [uv](https://docs.astral.sh/uv/), no installation is needed; replace `python` below by

```bash
uv run --with numpy --with pillow --with matplotlib python
```

## 6. Execution

| Command | What it does |
|---|---|
| `python cfw.py selftest` | 14 correctness checks |
| `python cfw.py all` | self-test and all experiments, about 1 minute; writes to `results/` |
| `python cfw.py security` | wrong keys, key reuse, replay, and moved blocks |
| `python cfw.py demo --image images/peppers.png --gamma 0.25` | one image, one crop; saves the ciphertext, tampered, and recovered images |

**Test input:** six 512×512 grayscale images in `images/`. The default keys `encryption-key-2026` and `watermark-key` are public demo strings for reproducibility, not real secrets. Use `--key1` and `--key2` for other keys.

## 7. Expected output and actual results

`python cfw.py selftest` must end with `RESULT: ALL TESTS PASSED`. The main results are:

| Item | This project | Paper |
|---|---|---|
| Restoration without tampering | identical to the original | fully reversible |
| Entropy of the watermarked ciphertext | 7.7223 | 7.7097 |
| 6.25% cropping | lossless | lossless |
| 25% cropping, Hamming recovery only | 20.15 dB | 19.65 dB |
| 25% cropping, final image | 37.35 dB | 37.27 dB |
| Cropping rate at which rho1 < rho2 first holds | 9% | 9% |
| PFD (probability of false decision), 25% cropping | 0.0030 | 0.0031 |

PSNR values are for Peppers here and for Woman in the paper; the other rows are averages over six images, except the 9% row.

Security tests (`python cfw.py security` and the last part of `all`):

| Test | Result |
|---|---|
| Wrong Key2 | 93.77% of the tags rejected (theory 93.75%) |
| Same Key1 for two images | keystream cancels: C1 xor C2 = Permute(I1 xor I2) |
| 25% region replaced by random bytes | 6.07% of the blocks missed by stage 1 |
| Zero-filled block, 20000 random Key2 | accepted by 6.00% of the keys ("blind keys") |
| Stored image replaced by another valid one | not detected |
| Two 128×128 regions exchanged | seen by stage 2 but not repaired |

Where to find the evidence:

- `results/log_*.txt`: complete program output
- `results/*.csv`: data behind every table and curve
- `results/*.png`: figures
- `docs/screenshots/`: execution screenshots (macOS)

All values are deterministic for the default keys and seed, except the runtime, which depends on the machine and varies slightly from run to run. The runtime in the report is taken from `results/table7_runtime.csv` (macOS). The screenshots in `docs/screenshots/` show an earlier run of the same program, so their runtime differs by a few milliseconds.

## 8. Limitations

- Passing the tests shows that the implementation works as described. It is **not** a proof of security, and neither the paper nor this project gives one.
- The 4-bit tag is short and is not bound to an image identifier or a block position, which allows the blind keys, replay, and relocation problems above. A fix is proposed in the report but not implemented.
- A key must not be reused for several images. The experiments do so only for reproducibility.
- The auxiliary matrices are assumed to be stored intact, as in the paper.
- The three methods compared in the paper were not implemented.

## 9. Contributions and acknowledgments

- **Scheme:** Qu et al. (see Section 2). This project does not claim the design.
- **This project:** implementation from the description in the paper, choices for details the paper leaves open, self-test, reproduction of the experiments, additional security tests, and analysis of inconsistencies in the paper.
- **AI assistance:** Claude (Anthropic), an AI assistant, was used to assist with the code, this README, and the presentation slides. I ran the code on my own computer, reviewed and revised the report, and take full responsibility for its content. The full statement is in the report.
- **Third-party material:** NumPy, Pillow, and Matplotlib; test images from https://github.com/mohammadimtiazz/standard-test-images-for-Image-Processing
