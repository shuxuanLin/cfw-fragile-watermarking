#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cfw.py - Ciphertext-domain Fragile Watermarking (re-implementation)

Paper implemented:
  L. Qu, X. Wang, J. Zhou, Y. Yuan, Y. Yang, Y. Xin,
  "Ciphertext-domain fragile watermarking using Hamming codes for dual-stage
  tamper detection and recovery",
  Journal of King Saud University - Computer and Information Sciences 38:51,
  https://doi.org/10.1007/s44443-025-00431-6

Pipeline (section numbers refer to the paper):
  4.1   image owner : XOR with a keystream, then permute the pixels   (Key1)
  4.2.1 cloud       : two POB compressions, 8 bits -> 5 bits (+ Aux1, Aux2)
  4.2.2 cloud       : (7,4) Hamming parity bits over distributed pixel groups
  4.2.3 cloud       : 4-bit keyed-hash tag per 2x2 block                (Key2)
  4.3.1 receiver    : stage 1, block-level detection   -> Flag1
  4.3.2 receiver    : stage 2, Hamming syndromes        -> Flag2
  4.3.3 receiver    : Hamming recovery, inverse POB, decryption -> Ir1
  4.3.4 receiver    : prediction-based pixel recovery (PPR)      -> Ir2

Usage:
  python cfw.py selftest
  python cfw.py demo --image images/peppers.png --gamma 0.25
  python cfw.py all  --images images --out results
  python cfw.py security

Only numpy, Pillow and matplotlib are required.
"""
import argparse
import csv
import hashlib
import hmac
import math
import os
import sys
import time

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------
# 0. Keyed pseudo-random material (SHAKE-256 used as an extendable-output PRG)
# ----------------------------------------------------------------------------

def _prg(key: bytes, label: bytes, nbytes: int) -> bytes:
    return hashlib.shake_256(key + b"|" + label).digest(nbytes)


def keystream(key: bytes, n: int) -> np.ndarray:
    """n pseudo-random bytes R_i derived from Key1."""
    return np.frombuffer(_prg(key, b"stream", n), dtype=np.uint8)


def permutation(key: bytes, n: int) -> np.ndarray:
    """Pixel permutation derived from Key1 (sort n 64-bit pseudo-random words)."""
    words = np.frombuffer(_prg(key, b"perm", 8 * n), dtype="<u8")
    return np.argsort(words, kind="stable")


# ----------------------------------------------------------------------------
# 4.1 Encryption: Ie = Permute(I xor R)
# ----------------------------------------------------------------------------

def encrypt(img: np.ndarray, key1: bytes) -> np.ndarray:
    flat = img.reshape(-1) ^ keystream(key1, img.size)
    return flat[permutation(key1, img.size)].reshape(img.shape)


def decrypt(cipher: np.ndarray, key1: bytes) -> np.ndarray:
    flat = np.empty(cipher.size, dtype=np.uint8)
    flat[permutation(key1, cipher.size)] = cipher.reshape(-1)
    return (flat ^ keystream(key1, cipher.size)).reshape(cipher.shape)


def to_plain_coords(mask: np.ndarray, key1: bytes) -> np.ndarray:
    """Move a ciphertext-domain mask back to plaintext pixel positions."""
    flat = np.empty(mask.size, dtype=mask.dtype)
    flat[permutation(key1, mask.size)] = mask.reshape(-1)
    return flat.reshape(mask.shape)


# ----------------------------------------------------------------------------
# 3 / 4.2.1 POB number system, applied twice (8 bits -> 7 bits -> 5 bits)
# ----------------------------------------------------------------------------

def _pob_rank(x: int, nbits: int):
    """Eq. (2): value = sum_j s_j * C(j, r_j), r_j = number of 1s in s_0..s_j."""
    ones, value = 0, 0
    for j in range(nbits):
        if (x >> j) & 1:
            ones += 1
            value += math.comb(j, ones)
    return ones, value


def _build_pob_tables():
    enc8_r = np.zeros(256, np.uint8)
    enc8_v = np.zeros(256, np.uint8)
    dec8 = np.zeros((9, 128), np.uint8)          # dec8[r1, v1] -> 8-bit pixel
    for x in range(256):
        r, v = _pob_rank(x, 8)
        enc8_r[x], enc8_v[x], dec8[r, v] = r, v, x
    vmax1 = int(enc8_v.max())                    # 69, fits in 7 bits
    enc7_r = np.zeros(128, np.uint8)
    enc7_v = np.zeros(128, np.uint8)
    dec7 = np.zeros((8, 32), np.uint8)           # dec7[r2, code5] -> 7-bit value
    for v1 in range(vmax1 + 1):
        r, v = _pob_rank(v1, 7)
        enc7_r[v1], enc7_v[v1], dec7[r, v] = r, v, v1
    return enc8_r, enc8_v, dec8, enc7_r, enc7_v, dec7, vmax1


ENC8_R, ENC8_V, DEC8, ENC7_R, ENC7_V, DEC7, VMAX1 = _build_pob_tables()


def pob_compress(cipher: np.ndarray):
    """8-bit ciphertext -> 5-bit code (0..21), Aux1 (0..8) and optimised Aux2' (Eq. 4)."""
    aux1 = ENC8_R[cipher]
    v1 = ENC8_V[cipher]
    aux2 = ENC7_R[v1].astype(np.int8)
    code5 = ENC7_V[v1]
    aux2p = aux2 - 8 * (code5 >= 16).astype(np.int8)     # Eq. (4)
    return code5, aux1, aux2p


def pob_decompress(data4: np.ndarray, aux1: np.ndarray, aux2p: np.ndarray) -> np.ndarray:
    """Inverse of pob_compress. data4 = the 4 low bits of the 5-bit code."""
    neg = aux2p < 0
    code5 = data4 | (neg.astype(np.uint8) << 4)          # MSB comes back from Aux2'
    aux2 = (aux2p + 8 * neg.astype(np.int8)).astype(np.uint8)   # Eq. (8)
    v1 = DEC7[aux2, np.minimum(code5, 31)]
    return DEC8[aux1, v1]


# ----------------------------------------------------------------------------
# 4.2.2 Distributed (7,4) Hamming parity bits
# ----------------------------------------------------------------------------
# Bit layout of one watermarked ciphertext pixel (Fig. 4 of the paper):
#   bit 7 (MSB)  : keyed-hash tag bit
#   bits 6..3    : the 4 data bits of the POB code
#   bits 2..0    : Hamming parity bits protecting the partner half of the group
#
# Fig. 3: 4x4 grid of blocks, white / black interleaved.
WHITE = [(0, 0), (0, 2), (1, 1), (1, 3), (2, 0), (2, 2), (3, 1), (3, 3)]   # w1..w8
BLACK = [(0, 1), (0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2)]   # b1..b8
DATA_BIT = [6, 5, 4, 3]            # round 1..4 use the 2nd..5th MSB as data bit
# Table 1: where P1, P2, P3 of each round go: (target block 0..3, LSB position 0..2)
SLOT = [[(0, 0), (1, 0), (2, 0)],
        [(0, 1), (1, 1), (3, 0)],
        [(0, 2), (2, 1), (3, 1)],
        [(1, 2), (2, 2), (3, 2)]]
DIRECTIONS = (((0, 1, 2, 3), (4, 5, 6, 7)), ((4, 5, 6, 7), (0, 1, 2, 3)))


def _block_views(a: np.ndarray, layout):
    bh, bw = a.shape[0] // 4, a.shape[1] // 4
    return [a[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw] for r, c in layout]


def _embed_parity(blocks):
    for src, tgt in DIRECTIONS:
        for rnd in range(4):
            d = [(blocks[s] >> DATA_BIT[rnd]) & 1 for s in src]
            parity = (d[0] ^ d[1] ^ d[3], d[0] ^ d[2] ^ d[3], d[1] ^ d[2] ^ d[3])   # Eq. (5)
            for p, (t, pos) in zip(parity, SLOT[rnd]):
                blocks[tgt[t]] |= (p << pos).astype(np.uint8)


def _hamming_check(blocks):
    """Eq. (7) + Table 2. Returns per-block tamper flags and the data-bit flips."""
    flag_d = [np.zeros(b.shape, bool) for b in blocks]     # a data bit is wrong
    flag_p = [np.zeros(b.shape, bool) for b in blocks]     # a parity bit is wrong
    flip = [np.zeros(b.shape, np.uint8) for b in blocks]
    for src, tgt in DIRECTIONS:
        for rnd in range(4):
            d = [(blocks[s] >> DATA_BIT[rnd]) & 1 for s in src]
            p = [(blocks[tgt[t]] >> pos) & 1 for t, pos in SLOT[rnd]]
            v3 = d[0] ^ d[1] ^ d[3] ^ p[0]
            v2 = d[0] ^ d[2] ^ d[3] ^ p[1]
            v1 = d[1] ^ d[2] ^ d[3] ^ p[2]
            syn = (v3 << 2) | (v2 << 1) | v1
            for code, i in ((6, 0), (5, 1), (3, 2), (7, 3)):          # D1, D2, D3, D4
                hit = syn == code
                flag_d[src[i]] |= hit
                flip[src[i]] |= (hit.astype(np.uint8) << DATA_BIT[rnd])
            for code, j in ((4, 0), (2, 1), (1, 2)):                  # P1, P2, P3
                flag_p[tgt[SLOT[rnd][j][0]]] |= (syn == code)
    return flag_d, flag_p, flip


# ----------------------------------------------------------------------------
# 4.2.3 Keyed-hash tag: first 4 bits of HMAC-SHA256(Key2, 28 low bits of a 2x2 block)
# ----------------------------------------------------------------------------

def _block_tags(wimg: np.ndarray, key2: bytes) -> np.ndarray:
    m, n = wimg.shape
    low7 = (wimg & 0x7F).reshape(m // 2, 2, n // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    buf = np.ascontiguousarray(low7).tobytes()
    digest = hmac.digest
    tags = np.fromiter((digest(key2, buf[i:i + 4], "sha256")[0] >> 4
                        for i in range(0, len(buf), 4)), dtype=np.uint8, count=len(buf) // 4)
    return tags.reshape(m // 2, n // 2)


def _tags_to_msb(tags: np.ndarray) -> np.ndarray:
    """Spread each 4-bit tag over the MSBs of the 4 pixels (left-to-right, top-to-bottom)."""
    m2, n2 = tags.shape
    bits = np.stack([(tags >> 3) & 1, (tags >> 2) & 1, (tags >> 1) & 1, tags & 1], axis=-1)
    return bits.reshape(m2, n2, 2, 2).transpose(0, 2, 1, 3).reshape(m2 * 2, n2 * 2).astype(np.uint8)


def _msb_to_tags(wimg: np.ndarray) -> np.ndarray:
    m, n = wimg.shape
    b = (wimg >> 7).reshape(m // 2, 2, n // 2, 2).transpose(0, 2, 1, 3).reshape(m // 2, n // 2, 4)
    return (b[..., 0] << 3) | (b[..., 1] << 2) | (b[..., 2] << 1) | b[..., 3]


# ----------------------------------------------------------------------------
# Cloud side: watermark generation and embedding
# ----------------------------------------------------------------------------

def _pad4(a: np.ndarray) -> np.ndarray:
    m, n = a.shape
    return np.pad(a, ((0, (-m) % 4), (0, (-n) % 4)))


def embed(cipher: np.ndarray, key2: bytes):
    """Returns the watermarked ciphertext Iw2 and the auxiliary data (Aux1, Aux2', shape)."""
    code5, aux1, aux2p = pob_compress(_pad4(cipher))
    wimg = ((code5 & 0x0F) << 3).astype(np.uint8)        # 4 data bits at bits 6..3
    for layout in (WHITE, BLACK):
        _embed_parity(_block_views(wimg, layout))         # -> Iw1
    wimg |= _tags_to_msb(_block_tags(wimg, key2)) << 7    # -> Iw2
    return wimg, (aux1, aux2p, cipher.shape)


# ----------------------------------------------------------------------------
# Receiver side: two-stage detection and hybrid recovery
# ----------------------------------------------------------------------------

def ppr(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Eq. (9): replace each flagged pixel by the mean of its intact 8-neighbours.
    Pixels without any intact neighbour are filled in further passes."""
    out = img.astype(np.float64)
    todo = mask.copy()
    while todo.any():
        ok = ~todo
        pv = np.pad(out * ok, 1)
        pc = np.pad(ok.astype(np.float64), 1)
        s = np.zeros_like(out)
        c = np.zeros_like(out)
        m, n = out.shape
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                s += pv[dy:dy + m, dx:dx + n]
                c += pc[dy:dy + m, dx:dx + n]
        fill = todo & (c > 0)
        if not fill.any():
            break
        out[fill] = np.rint(s[fill] / c[fill])
        todo &= ~fill
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_and_recover(wimg: np.ndarray, aux, key1: bytes, key2: bytes) -> dict:
    aux1, aux2p, shape = aux
    m, n = shape
    # ---- stage 1: block-level keyed-hash check (4.3.1) ----
    bad_block = _msb_to_tags(wimg) != _block_tags(wimg, key2)
    flag1 = np.repeat(np.repeat(bad_block, 2, axis=0), 2, axis=1)
    # ---- stage 2: Hamming syndromes over distributed pixel groups (4.3.2) ----
    flag_d = np.zeros(wimg.shape, bool)
    flag_p = np.zeros(wimg.shape, bool)
    flip = np.zeros(wimg.shape, np.uint8)
    for layout in (WHITE, BLACK):
        fd, fp, fl = _hamming_check(_block_views(wimg, layout))
        for dst, parts in ((flag_d, fd), (flag_p, fp), (flip, fl)):
            for view, part in zip(_block_views(dst, layout), parts):
                view[...] = part
    flag2 = flag_d | flag_p
    # ---- Hamming recovery: flip data bits only where Flag1 = Flag2 = 1 (4.3.3) ----
    fixed = wimg ^ (flip * flag1.astype(np.uint8))
    cipher_rec = pob_decompress((fixed >> 3) & 0x0F, aux1, aux2p)[:m, :n]
    ir1 = decrypt(cipher_rec, key1)
    flag1, flag2 = flag1[:m, :n], flag2[:m, :n]
    rho1, rho2 = int(flag1.sum()), int(flag2.sum())
    # ---- hybrid recovery (IHR): choose the more reliable mask, PPR if needed ----
    ir2 = ppr(ir1, to_plain_coords(flag1, key1))
    use_ppr = rho1 < rho2
    return {"flag1": flag1, "flag2": flag2, "flag2_data": flag_d[:m, :n],
            "rho1": rho1, "rho2": rho2, "ir1": ir1, "ir2": ir2,
            "use_ppr": use_ppr, "final": ir2 if use_ppr else ir1,
            "mask": flag1 if use_ppr else flag2}


# ----------------------------------------------------------------------------
# Attacks on the watermarked ciphertext
# ----------------------------------------------------------------------------

def crop_side(shape, gamma: float) -> int:
    """Side of a square covering a fraction gamma of the image (even, as in Table 4)."""
    return int(2 * round(math.sqrt(gamma * shape[0] * shape[1]) / 2))


def attack_crop(wimg, gamma, where="topleft"):
    out = wimg.copy()
    side = crop_side(wimg.shape, gamma)
    if where == "center":
        y0, x0 = (wimg.shape[0] - side) // 2, (wimg.shape[1] - side) // 2
    else:
        y0 = x0 = 0
    out[y0:y0 + side, x0:x0 + side] = 0
    return out


def attack_noise(wimg, rho, rng):
    """Change rho randomly chosen pixels to a different random value."""
    out = wimg.copy().reshape(-1)
    idx = rng.choice(out.size, size=rho, replace=False)
    out[idx] = (out[idx].astype(np.int64) + rng.integers(1, 256, size=rho)) % 256
    return out.reshape(wimg.shape)


def attack_blocks(wimg, regions):
    """Zero out rectangles given as (grid_row, grid_col, y0, x0, height, width) in block units."""
    out = wimg.copy()
    bh, bw = wimg.shape[0] // 4, wimg.shape[1] // 4
    for r, c, y0, x0, h, w in regions:
        out[r * bh + y0:r * bh + y0 + h, c * bw + x0:c * bw + x0 + w] = 0
    return out


def fig11_patterns(shape, rng):
    """The six tampering patterns of Fig. 11 (a-c should be lossless, d-f should not)."""
    bh, bw = shape[0] // 4, shape[1] // 4
    full = lambda rc: (rc[0], rc[1], 0, 0, bh, bw)
    q = bh // 2
    w, b = WHITE, BLACK
    return [
        ("(a) w1 + b6, full blocks", "blocks", [full(w[0]), full(b[5])], True),
        ("(b) w1 + b3, full blocks", "blocks", [full(w[0]), full(b[2])], True),
        ("(c) b1 full + 4 white parts", "blocks",
         [full(b[0]), (*w[0], 0, 0, q, q), (*w[1], 0, q, q, q), (*w[4], q, 0, q, q), (*w[5], q, q, q, q)], True),
        ("(d) w1, w5: same position", "blocks", [(*w[0], 0, 0, q, q), (*w[4], 0, 0, q, q)], False),
        ("(e) w1 + w5, full blocks", "blocks", [full(w[0]), full(w[4])], False),
        ("(f) random scatter 6.25%", "noise", shape[0] * shape[1] // 16, False),
    ]


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def psnr(a, b) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def entropy(a) -> float:
    p = np.bincount(a.reshape(-1), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def detection_rates(truth, flag):
    """PFR, PFA, PFD (Section 4.4 of the paper).
    PFR = share of intact pixels flagged, PFA = share of tampered pixels missed,
    PFD = overall share of misjudged pixels. These are the definitions given in the
    paper's text and required by its Eq. (12); the denominators printed in Eqs. (10)
    and (11) are swapped with respect to them. truth = pixels whose value changed."""
    mn = truth.size
    rho = int(truth.sum())
    rho_ft = int((flag & ~truth).sum())      # intact pixels judged tampered
    rho_tf = int((truth & ~flag).sum())      # tampered pixels judged intact
    pfr = rho_ft / (mn - rho) if mn > rho else 0.0
    pfa = rho_tf / rho if rho else 0.0
    pfd = rho / mn * pfa + (1 - rho / mn) * pfr          # Eq. (12) = (rho_ft + rho_tf) / mn
    return pfr, pfa, pfd


# ----------------------------------------------------------------------------
# Convenience wrappers
# ----------------------------------------------------------------------------

def load_gray(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def protect(img, key1, key2):
    cipher = encrypt(img, key1)
    wimg, aux = embed(cipher, key2)
    return cipher, wimg, aux


def fmt_db(x: float) -> str:
    return "  inf" if math.isinf(x) else f"{x:5.2f}"


def list_images(folder):
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".tif", ".tiff", ".bmp", ".jpg")))
    if not names:
        sys.exit(f"no images found in {folder}")
    return [(os.path.splitext(f)[0], load_gray(os.path.join(folder, f))) for f in names]


# Numbers printed in the paper, shown next to ours for comparison.
PAPER_T3_AVG = (6.9221, 7.9969, 7.7097)
PAPER_T4 = {0.06: (15876, 15217, 0.0017, 0.0000, float("inf"), 43.76),
            0.07: (18496, 17839, 0.0019, 0.0014, 44.80, 43.06),
            0.08: (20736, 20625, 0.0010, 0.0033, 38.49, 42.58),
            0.09: (23716, 23828, 0.0023, 0.0067, 34.54, 41.97),
            0.10: (26244, 27013, 0.0025, 0.0102, 32.26, 41.49)}
PAPER_T5 = {0.05: (0, 0, 0), 0.10: (0.0025, 0, 0.0024), 0.15: (0.0023, 0, 0.0019), 0.20: (0.0031, 0, 0.0025),
            0.25: (0.0042, 0, 0.0031), 0.30: (0.0052, 0, 0.0037), 0.40: (0.0122, 0, 0.0043), 0.50: (0.0123, 0, 0.0056)}
PAPER_T6 = {200: (0, 0, 0), 400: (0, 0, 0), 600: (0, 0, 0), 800: (0, 0, 0), 1000: (0.0001, 0.0030, 0.0001),
            1200: (0.0001, 0.0042, 0.0001), 1600: (0.0001, 0.0044, 0.0001), 2000: (0.0002, 0.0075, 0.0003)}
PAPER_T7_AVG = (0.013, 92.22, 46.0)     # seconds, MATLAB R2020a (detection: 41.9-50.1 s)


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------

def run_selftest(key1, key2, images=None):
    print("== Self-test =================================================================")
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    allb = np.arange(256, dtype=np.uint8).reshape(16, 16)
    code5, aux1, aux2p = pob_compress(allb)
    check("POB 8->7 bit values fit in 7 bits", VMAX1 == 69, f"(max = {VMAX1})")
    check("POB 7->5 bit codes lie in [0, 21]", int(code5.max()) == 21, f"(max = {int(code5.max())})")
    check("Aux1 in [0, 8], Aux2' in [-8, 7]",
          0 <= aux1.min() and aux1.max() == 8 and aux2p.min() >= -8 and aux2p.max() <= 7,
          f"(Aux1 {aux1.min()}..{aux1.max()}, Aux2' {aux2p.min()}..{aux2p.max()})")
    check("double POB compression is reversible for all 256 values",
          np.array_equal(pob_decompress(code5 & 15, aux1, aux2p), allb))

    rng = np.random.default_rng(1)
    tests = images or [("random 512x512", rng.integers(0, 256, (512, 512), dtype=np.uint8))]
    tests = list(tests) + [("random 510x509 (padding)", rng.integers(0, 256, (510, 509), dtype=np.uint8))]
    for name, img in tests:
        cipher, wimg, aux = protect(img, key1, key2)
        res = detect_and_recover(wimg, aux, key1, key2)
        check(f"no tampering -> exact image, empty masks [{name}]",
              np.array_equal(res["final"], img) and res["rho1"] == 0 and res["rho2"] == 0)
    img = tests[0][1]
    cipher, wimg, aux = protect(img, key1, key2)
    check("decryption inverts encryption", np.array_equal(decrypt(cipher, key1), img))
    # one flipped bit in each of 200 pixels taken from different distributed groups
    bh, bw = wimg.shape[0] // 4, wimg.shape[1] // 4
    pos = rng.choice(bh * bw, size=200, replace=False)
    tam = wimg.copy()
    for k, p in enumerate(pos):
        r, c = (WHITE if k % 2 == 0 else BLACK)[rng.integers(0, 8)]
        tam[r * bh + p // bw, c * bw + p % bw] ^= np.uint8(1 << rng.integers(0, 7))
    res = detect_and_recover(tam, aux, key1, key2)
    hit = int((res["flag2"] & (tam != wimg)).sum())
    check("200 single-bit errors: all located by Hamming syndromes", hit == 200, f"({hit}/200)")
    miss = int(((tam != wimg) & ~res["flag1"]).sum())
    check("  ... and corrected wherever the block tag also fails",
          int((res["ir1"] != img).sum()) <= miss, f"({miss} pixels escaped the 4-bit tag)")
    print("  RESULT:", "ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


def exp_entropy(images, key1, key2, out):
    print("\n== Table 3: entropy (bits) ====================================================")
    print(f"  {'image':<12}{'original':>10}{'ciphertext':>12}{'watermarked':>13}")
    rows = []
    for name, img in images:
        cipher, wimg, _ = protect(img, key1, key2)
        rows.append((name, entropy(img), entropy(cipher), entropy(wimg)))
        print(f"  {name:<12}{rows[-1][1]:>10.4f}{rows[-1][2]:>12.4f}{rows[-1][3]:>13.4f}")
    avg = [float(np.mean([r[i] for r in rows])) for i in (1, 2, 3)]
    print(f"  {'average':<12}{avg[0]:>10.4f}{avg[1]:>12.4f}{avg[2]:>13.4f}")
    print(f"  {'paper avg':<12}{PAPER_T3_AVG[0]:>10.4f}{PAPER_T3_AVG[1]:>12.4f}{PAPER_T3_AVG[2]:>13.4f}")
    save_csv(out, "table3_entropy.csv", ["image", "original", "ciphertext", "watermarked"], rows)
    return rows


def crop_run(img, wimg, aux, key1, key2, gamma, where="topleft"):
    tam = attack_crop(wimg, gamma, where)
    res = detect_and_recover(tam, aux, key1, key2)
    truth = tam != wimg
    res.update(truth=truth, tampered=tam,
               r1=detection_rates(truth, res["flag1"]), r2=detection_rates(truth, res["flag2"]),
               rsel=detection_rates(truth, res["mask"]),
               p1=psnr(img, res["ir1"]), p2=psnr(img, res["ir2"]), pf=psnr(img, res["final"]))
    return res


def exp_table4(images, key1, key2, out, focus):
    name, img = next((x for x in images if x[0] == focus), images[0])
    print(f"\n== Table 4: decision statistics, top-left square crop [{name}] ===================")
    print("  (second line of each pair: values printed in the paper for its 'Woman' image)")
    print(f"  {'gamma':>6}{'side':>6}{'rho1':>8}{'rho2':>8}{'PFD1':>9}{'PFD2':>9}{'PSNR Ir1':>10}{'PSNR Ir2':>10}  chosen")
    cipher, wimg, aux = protect(img, key1, key2)
    rows = []
    for g in (0.06, 0.07, 0.08, 0.09, 0.10):
        r = crop_run(img, wimg, aux, key1, key2, g)
        rows.append((g, crop_side(img.shape, g), r["rho1"], r["rho2"], r["r1"][2], r["r2"][2], r["p1"], r["p2"],
                     "Flag1+PPR" if r["use_ppr"] else "Flag2+Hamming"))
        print(f"  {g:>6.0%}{rows[-1][1]:>6}{r['rho1']:>8}{r['rho2']:>8}{r['r1'][2]:>9.4f}{r['r2'][2]:>9.4f}"
              f"{fmt_db(r['p1']):>10}{fmt_db(r['p2']):>10}  {rows[-1][8]}")
        p = PAPER_T4[g]
        print(f"  {'paper':>6}{'':>6}{p[0]:>8}{p[1]:>8}{p[2]:>9.4f}{p[3]:>9.4f}{fmt_db(p[4]):>10}{fmt_db(p[5]):>10}")
    save_csv(out, "table4_decision.csv",
             ["gamma", "side", "rho1", "rho2", "PFD1", "PFD2", "PSNR_Ir1", "PSNR_Ir2", "chosen"], rows)
    return rows


GAMMAS_CURVE = (0.05, 0.06, 0.0625, 0.07, 0.08, 0.09, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30, 0.35)


def exp_psnr_curve(images, key1, key2, out):
    print("\n== Fig. 10: PSNR (dB) of the final recovered image vs. crop ratio ===============")
    print("  " + f"{'image':<11}" + "".join(f"{g * 100:>7.4g}%" for g in GAMMAS_CURVE))
    rows, curves = [], {}
    for name, img in images:
        cipher, wimg, aux = protect(img, key1, key2)
        vals = []
        for g in GAMMAS_CURVE:
            r = crop_run(img, wimg, aux, key1, key2, g)
            vals.append(r["pf"])
            rows.append((name, g, r["p1"], r["p2"], r["pf"], int(r["use_ppr"])))
        curves[name] = vals
        print("  " + f"{name:<11}" + "".join(f"{fmt_db(v):>8}" for v in vals))
    save_csv(out, "fig10_psnr_vs_gamma.csv", ["image", "gamma", "PSNR_Ir1", "PSNR_Ir2", "PSNR_final", "used_PPR"], rows)
    return curves


def exp_fig11(images, key1, key2, out, focus, seed):
    name, img = next((x for x in images if x[0] == focus), images[0])
    print(f"\n== Fig. 11: lossless-recovery condition [{name}] =================================")
    print(f"  {'pattern':<30}{'gamma':>8}{'expected':>10}{'PSNR Ir1':>10}{'final':>8}  verdict")
    cipher, wimg, aux = protect(img, key1, key2)
    rows, shots = [], []
    for label, kind, spec, lossless in fig11_patterns(img.shape, np.random.default_rng(seed)):
        tam = attack_blocks(wimg, spec) if kind == "blocks" else attack_noise(wimg, spec, np.random.default_rng(seed))
        res = detect_and_recover(tam, aux, key1, key2)
        gamma = float((tam != wimg).mean())
        p1, pf = psnr(img, res["ir1"]), psnr(img, res["final"])
        got = math.isinf(p1)
        verdict = "as in paper" if got == lossless else "DIFFERS"
        rows.append((label, gamma, "lossless" if lossless else "lossy", p1, pf, verdict))
        shots.append((label, tam, res))
        print(f"  {label:<30}{gamma:>8.2%}{rows[-1][2]:>10}{fmt_db(p1):>10}{fmt_db(pf):>8}  {verdict}")
    save_csv(out, "fig11_lossless_condition.csv", ["pattern", "gamma", "expected", "PSNR_Ir1", "PSNR_final", "verdict"], rows)
    return rows, shots, (name, img, wimg)


def exp_table5(images, key1, key2, out):
    print("\n== Table 5: detection errors under cropping (average over images) ==============")
    print(f"  {'gamma':>6}{'PFR':>9}{'PFA':>9}{'PFD':>9}   |{'paper PFR':>10}{'PFA':>8}{'PFD':>8}")
    prot = [(img, *protect(img, key1, key2)) for _, img in images]
    rows = []
    for g in PAPER_T5:
        acc = np.mean([crop_run(img, w, aux, key1, key2, g)["rsel"] for img, _, w, aux in prot], axis=0)
        rows.append((g, *acc))
        p = PAPER_T5[g]
        print(f"  {g:>6.0%}{acc[0]:>9.4f}{acc[1]:>9.4f}{acc[2]:>9.4f}   |{p[0]:>10.4f}{p[1]:>8.4f}{p[2]:>8.4f}")
    save_csv(out, "table5_cropping.csv", ["gamma", "PFR", "PFA", "PFD"], rows)
    return rows


def exp_table6(images, key1, key2, out, seed, repeats=5):
    print(f"\n== Table 6: detection errors under random noise (average, {repeats} runs per image) ====")
    print(f"  {'rho':>6}{'PFR':>9}{'PFA':>9}{'PFD':>9}{'PSNR':>8}   |{'paper PFR':>10}{'PFA':>8}{'PFD':>8}")
    prot = [(img, *protect(img, key1, key2)) for _, img in images]
    rng = np.random.default_rng(seed)
    rows = []
    for rho in PAPER_T6:
        acc, ps = [], []
        for img, _, w, aux in prot:
            for _ in range(repeats):
                tam = attack_noise(w, rho, rng)
                res = detect_and_recover(tam, aux, key1, key2)
                acc.append(detection_rates(tam != w, res["mask"]))
                ps.append(min(psnr(img, res["final"]), 99.0))
        acc = np.mean(acc, axis=0)
        rows.append((rho, *acc, float(np.mean(ps))))
        p = PAPER_T6[rho]
        print(f"  {rho:>6}{acc[0]:>9.4f}{acc[1]:>9.4f}{acc[2]:>9.4f}{rows[-1][4]:>8.2f}   |{p[0]:>10.4f}{p[1]:>8.4f}{p[2]:>8.4f}")
    save_csv(out, "table6_noise.csv", ["rho", "PFR", "PFA", "PFD", "mean_PSNR_capped_99"], rows)
    return rows


def exp_runtime(images, key1, key2, out):
    print("\n== Table 7: runtime in seconds (this machine, Python) ==========================")
    print(f"  {'image':<12}{'encrypt':>9}{'embed':>9}{'detect+recover (25% crop)':>28}")
    rows = []
    for name, img in images:
        t0 = time.perf_counter(); cipher = encrypt(img, key1)
        t1 = time.perf_counter(); wimg, aux = embed(cipher, key2)
        t2 = time.perf_counter(); detect_and_recover(attack_crop(wimg, 0.25), aux, key1, key2)
        t3 = time.perf_counter()
        rows.append((name, t1 - t0, t2 - t1, t3 - t2))
        print(f"  {name:<12}{rows[-1][1]:>9.3f}{rows[-1][2]:>9.3f}{rows[-1][3]:>28.3f}")
    avg = [float(np.mean([r[i] for r in rows])) for i in (1, 2, 3)]
    print(f"  {'average':<12}{avg[0]:>9.3f}{avg[1]:>9.3f}{avg[2]:>28.3f}")
    print(f"  {'paper avg':<12}{PAPER_T7_AVG[0]:>9.3f}{PAPER_T7_AVG[1]:>9.2f}{'41.9 - 50.1':>28}   (MATLAB R2020a)")
    save_csv(out, "table7_runtime.csv", ["image", "encrypt_s", "embed_s", "detect_recover_s"], rows)
    return rows


def exp_tag_blindspot(images, key1, key2, out, seed):
    """Extra checks that follow from the 4-bit tag (not reported in the paper)."""
    print("\n== Extra: consequences of the 4-bit block tag ==================================")
    rng = np.random.default_rng(seed)
    name, img = images[0]
    cipher, wimg, aux = protect(img, key1, key2)
    tam = wimg.copy()
    side = crop_side(img.shape, 0.25)
    tam[:side, :side] = rng.integers(0, 256, (side, side), dtype=np.uint8)
    res = detect_and_recover(tam, aux, key1, key2)
    blocks = (side // 2) ** 2
    missed = blocks - int(res["flag1"][:side, :side].sum()) // 4
    print(f"  25% region replaced by random bytes: stage 1 misses {missed} of {blocks} blocks "
          f"= {missed / blocks:.2%}  (theory 1/16 = 6.25%)")
    print(f"     PSNR Ir1 = {fmt_db(psnr(img, res['ir1']))} dB, final = {fmt_db(psnr(img, res['final']))} dB")
    zero = bytes(4)
    trials = 20000
    blind = sum(hmac.digest(rng.bytes(16), zero, "sha256")[0] >> 4 == 0 for _ in range(trials))
    print(f"  Zero-filled crop: its tag reads 0000, which equals the expected tag for {blind} of {trials} "
          f"random Key2 values = {blind / trials:.2%}  (theory 6.25%)")
    mine = hmac.digest(key2, zero, "sha256")[0] >> 4
    print(f"     the Key2 used in this run gives expected tag {mine:04b} for an all-zero block"
          f" -> zero-filled crops are {'NOT ' if mine == 0 else ''}detected by stage 1")
    # same image, same 6.25% crop (one whole block), a normal key versus a 'blind' key
    weak = next(k for k in (f"watermark-key-{i}".encode() for i in range(2000, 3000))
                if hmac.digest(k, zero, "sha256")[0] >> 4 == 0)
    rows = [("random-content miss rate", missed / blocks), ("blind keys for zero crop", blind / trials)]
    print(f"  One whole block cropped (6.25%), which the scheme should recover without loss:")
    for label, k2 in (("Key2 of this run", key2), (f"blind Key2 '{weak.decode()}'", weak)):
        cipher, wimg, aux = protect(img, key1, k2)
        r = crop_run(img, wimg, aux, key1, k2, 0.0625)
        print(f"     {label:<34} rho1 = {r['rho1']:>6}, rho2 = {r['rho2']:>6}, final PSNR = {fmt_db(r['pf'])} dB")
        rows.append((f"6.25% crop, {label}: final PSNR", r["pf"]))
    save_csv(out, "extra_tag_blindspot.csv", ["quantity", "value"], rows)
    return rows


def exp_security(images, key1, key2, out):
    """Security-oriented tests of this implementation (not reported in the paper).
    They show concrete weaknesses or expected behaviour; passing them is not a security proof."""
    print("\n== Security tests =============================================================")
    (na, a), (nb, b) = images[0], images[1]
    rows = []

    print("  [S1] wrong keys")
    cipher, wimg, aux = protect(a, key1, key2)
    p = psnr(a, detect_and_recover(wimg, aux, key1 + b"x", key2)["ir1"])
    print(f"     wrong Key1: PSNR of the decrypted image = {fmt_db(p)} dB")
    miss = float((_msb_to_tags(wimg) != _block_tags(wimg, key2 + b"x")).mean())
    print(f"     wrong Key2: {miss:.2%} of the block tags are rejected  (theory 15/16 = 93.75%)")
    rows += [("wrong Key1: PSNR", p), ("wrong Key2: rejected tags", miss)]

    print("  [S2] the same Key1 used for two images")
    ca, cb = encrypt(a, key1), encrypt(b, key1)
    leak = np.array_equal(decrypt(ca, key1) ^ decrypt(cb, key1),
                          to_plain_coords(ca ^ cb, key1))
    e_same, e_diff = entropy(ca ^ cb), entropy(ca ^ encrypt(b, key1 + b"|image-2"))
    print(f"     C1 xor C2 equals Permute(I1 xor I2): {leak}")
    print(f"     entropy of C1 xor C2: same Key1 {e_same:.4f} bits, one key per image {e_diff:.4f} bits")
    rows += [("keystream cancels", int(leak)), ("entropy, same Key1", e_same), ("entropy, key per image", e_diff)]

    print("  [S3] replay: the stored image is replaced by another one protected with the same Key2")
    _, wb, auxb = protect(b, key1, key2)
    res = detect_and_recover(wb, auxb, key1, key2)
    print(f"     '{na}' replaced by '{nb}': rho1 = {res['rho1']}, rho2 = {res['rho2']}, "
          f"receiver obtains '{nb}': {np.array_equal(res['final'], b)}")
    rows += [("replay: rho1", res["rho1"]), ("replay: rho2", res["rho2"])]

    print("  [S4] moving valid blocks: two 128x128 regions of the ciphertext are swapped")
    bh, bw = wimg.shape[0] // 4, wimg.shape[1] // 4
    tam = wimg.copy()
    tam[:bh, :bw], tam[bh:2 * bh, 2 * bw:3 * bw] = wimg[bh:2 * bh, 2 * bw:3 * bw], wimg[:bh, :bw]
    res = detect_and_recover(tam, aux, key1, key2)
    pf = psnr(a, res["final"])
    print(f"     {int((tam != wimg).sum())} pixels changed: rho1 = {res['rho1']}, rho2 = {res['rho2']}, "
          f"final PSNR = {fmt_db(pf)} dB")
    rows += [("moved blocks: rho1", res["rho1"]), ("moved blocks: rho2", res["rho2"]), ("moved blocks: final PSNR", pf)]
    save_csv(out, "security_tests.csv", ["quantity", "value"], rows)
    return rows


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------

def save_csv(out, name, header, rows):
    if not out:
        return
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_pipeline(path, name, img, key1, key2, gammas=(0.0625, 0.25)):
    plt = _plt()
    cipher, wimg, aux = protect(img, key1, key2)
    fig, ax = plt.subplots(len(gammas) + 1, 6, figsize=(15, 2.75 * (len(gammas) + 1)))
    for a in ax.ravel():
        a.axis("off")
    gray = dict(cmap="gray", vmin=0, vmax=255)
    for a, (im, t) in zip(ax[0], ((img, "Original I"), (cipher, "Ciphertext Ie"), (wimg, "Watermarked ciphertext Iw2"))):
        a.imshow(im, **gray); a.set_title(t, fontsize=10)
    h = np.bincount(wimg.reshape(-1), minlength=256)
    ax[0, 3].axis("on"); ax[0, 3].bar(range(256), np.bincount(cipher.reshape(-1), minlength=256), width=1, color="#888")
    ax[0, 3].set_title("Histogram of Ie", fontsize=10); ax[0, 3].tick_params(labelsize=7)
    ax[0, 4].axis("on"); ax[0, 4].bar(range(256), h, width=1, color="#1f4e79")
    ax[0, 4].set_title("Histogram of Iw2", fontsize=10); ax[0, 4].tick_params(labelsize=7)
    for row, g in zip(ax[1:], gammas):
        r = crop_run(img, wimg, aux, key1, key2, g)
        items = ((r["tampered"], f"Tampered ciphertext (crop {g:.2%})", gray),
                 (r["flag1"], f"Flag1 (hash), rho1 = {r['rho1']}", dict(cmap="gray")),
                 (r["flag2"], f"Flag2 (Hamming), rho2 = {r['rho2']}", dict(cmap="gray")),
                 (r["ir1"], f"Ir1 Hamming only: {fmt_db(r['p1']).strip()} dB", gray),
                 (r["ir2"], f"Ir2 after PPR: {fmt_db(r['p2']).strip()} dB", gray),
                 (r["final"], "Chosen: " + ("Flag1 + PPR" if r["use_ppr"] else "Flag2 + Hamming"), gray))
        for a, (im, t, kw) in zip(row, items):
            a.imshow(im, **kw); a.set_title(t, fontsize=10)
    fig.suptitle(f"{name}: encryption, watermark embedding, tampering, two-stage detection and recovery", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def fig_curve(path, curves):
    plt = _plt()
    fig, a = plt.subplots(figsize=(7.5, 4.4))
    top = 62
    for name, vals in curves.items():
        a.plot([g * 100 for g in GAMMAS_CURVE], [top if math.isinf(v) else v for v in vals], marker="o", ms=4, label=name)
    a.axhline(top, color="gray", lw=0.8, ls=":"); a.axvline(8, color="gray", lw=0.8, ls="--")
    yt = list(range(25, 60, 5))
    a.set_yticks(yt + [top]); a.set_yticklabels([str(v) for v in yt] + ["lossless"])
    a.set_xlabel("Tampering (cropping) rate (%)"); a.set_ylabel("PSNR of recovered image (dB)")
    a.set_title("Recovered-image quality vs. cropping rate (top-left square crop)")
    a.grid(alpha=0.3); a.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def fig_patterns(path, shots, base):
    plt = _plt()
    name, img, wimg = base
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.4))
    for k, (label, tam, res) in enumerate(shots):
        ax[0, k].imshow(tam, cmap="gray", vmin=0, vmax=255); ax[0, k].set_title(label, fontsize=9)
        ax[1, k].imshow(res["final"], cmap="gray", vmin=0, vmax=255)
        ax[1, k].set_title(f"Ir1 {fmt_db(psnr(img, res['ir1'])).strip()} dB, final {fmt_db(psnr(img, res['final'])).strip()} dB", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(f"{name}: tampering patterns of Fig. 11 (top) and recovered images (bottom)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Ciphertext-domain fragile watermarking (Qu et al., JKSUCIS 38:51)")
    ap.add_argument("command", choices=["selftest", "demo", "all", "security"])
    ap.add_argument("--images", default="images", help="folder with grayscale test images")
    ap.add_argument("--image", default=None, help="single image for 'demo'")
    ap.add_argument("--gamma", type=float, default=0.25, help="crop ratio for 'demo'")
    ap.add_argument("--where", choices=["topleft", "center"], default="center", help="crop position for 'demo'")
    ap.add_argument("--focus", default="peppers", help="image used for Table 4 and Fig. 11")
    ap.add_argument("--out", default="results", help="output folder for CSV files and figures")
    ap.add_argument("--key1", default="encryption-key-2026", help="Key1 (image owner)")
    ap.add_argument("--key2", default="watermark-key", help="Key2 (watermark)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    key1, key2 = args.key1.encode(), args.key2.encode()
    t_start = time.perf_counter()
    print(f"cfw.py | python {sys.version.split()[0]} | numpy {np.__version__} | command: {args.command}")

    if args.command == "selftest":
        imgs = list_images(args.images) if os.path.isdir(args.images) else None
        sys.exit(0 if run_selftest(key1, key2, imgs) else 1)

    if args.command == "demo":
        path = args.image or os.path.join(args.images, args.focus + ".png")
        img = load_gray(path)
        cipher, wimg, aux = protect(img, key1, key2)
        r = crop_run(img, wimg, aux, key1, key2, args.gamma, args.where)
        print(f"image {path} {img.shape}, crop {args.gamma:.2%} ({args.where})")
        print(f"  rho1 (hash) = {r['rho1']}, rho2 (Hamming) = {r['rho2']} -> " + ("Flag1 + PPR" if r["use_ppr"] else "Flag2 + Hamming only"))
        print(f"  PSNR Ir1 = {fmt_db(r['p1'])} dB, Ir2 = {fmt_db(r['p2'])} dB, final = {fmt_db(r['pf'])} dB")
        print("  PFR / PFA / PFD (chosen mask) = %.4f / %.4f / %.4f" % r["rsel"])
        os.makedirs(args.out, exist_ok=True)
        for tag, arr in (("cipher", cipher), ("watermarked", wimg), ("tampered", r["tampered"]), ("recovered", r["final"])):
            Image.fromarray(arr).save(os.path.join(args.out, f"demo_{tag}.png"))
        print(f"  images written to {args.out}/demo_*.png")
        return

    images = list_images(args.images)
    if args.command == "security":
        exp_security(images, key1, key2, args.out)
        return
    print(f"images: {', '.join(n for n, _ in images)}  ({images[0][1].shape[0]}x{images[0][1].shape[1]})")
    ok = run_selftest(key1, key2, images)
    exp_entropy(images, key1, key2, args.out)
    exp_table4(images, key1, key2, args.out, args.focus)
    curves = exp_psnr_curve(images, key1, key2, args.out)
    _, shots, base = exp_fig11(images, key1, key2, args.out, args.focus, args.seed)
    exp_table5(images, key1, key2, args.out)
    exp_table6(images, key1, key2, args.out, args.seed)
    exp_runtime(images, key1, key2, args.out)
    exp_tag_blindspot(images, key1, key2, args.out, args.seed)
    for name, img in images:
        fig_pipeline(os.path.join(args.out, f"pipeline_{name}.png"), name, img, key1, key2)
    fig_curve(os.path.join(args.out, "fig10_psnr_vs_gamma.png"), curves)
    fig_patterns(os.path.join(args.out, "fig11_patterns.png"), shots, base)
    print(f"\nfigures and CSV files written to {args.out}/   total time {time.perf_counter() - t_start:.1f} s")
    print("self-test:", "ALL TESTS PASSED" if ok else "SOME TESTS FAILED")


if __name__ == "__main__":
    main()
