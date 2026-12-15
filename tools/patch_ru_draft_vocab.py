#!/usr/bin/env python3
"""Add all Cyrillic tokens to n_base in a .basalt model's mtp/draft_vocab section.

Basalt's MTP drafter screens the leading sorted prefix (n_base) on every draft
step, while tail tokens are only added dynamically when they appear in the
prompt. Published Qwen4-35B-A3B-NVFP4 packs omit ~18,438 Cyrillic tokens from
mtp/draft_vocab while keeping ~55,301 CJK Han tokens in the tail.

This tool swaps out trailing CJK Han tail tokens for the missing Cyrillic tokens
from tokenizer/vocab.json and promotes all Cyrillic tokens into n_base, keeping
the exact section byte size unchanged and updating the header SHA-256 in place.

Usage:
  python3 tools/patch_ru_draft_vocab.py MODEL.basalt --check
  python3 tools/patch_ru_draft_vocab.py MODEL.basalt --apply [--backup-dir DIR]
  python3 tools/patch_ru_draft_vocab.py MODEL.basalt --restore [--backup-dir DIR]
"""
import argparse
import hashlib
import json
import os
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import model_file


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_U2B = {v: k for k, v in bytes_to_unicode().items()}


def decode_tok(t: str) -> str:
    try:
        return bytes(_U2B[c] for c in t).decode("utf-8", errors="ignore")
    except Exception:
        return t


def is_cyrillic(s: str) -> bool:
    return any("\u0400" <= c <= "\u04ff" for c in s)


def is_cjk(s: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in s)


def split_n_base(ids):
    n_base = len(ids)
    for i in range(1, len(ids)):
        if ids[i] < ids[i - 1]:
            n_base = i
            break
    return n_base


def main():
    ap = argparse.ArgumentParser(
        description="Inspect/patch Cyrillic coverage in .basalt mtp/draft_vocab"
    )
    ap.add_argument("model", help="Path to .basalt model file")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only inspection")
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Add/promote all Cyrillic tokens into n_base in-place",
    )
    mode.add_argument(
        "--restore",
        action="store_true",
        help="Restore header + draft_vocab from backup-dir",
    )
    ap.add_argument(
        "--backup-dir",
        default=None,
        help="Backup directory (default: <model_dir>/draft_vocab_ru_backup)",
    )
    args = ap.parse_args()

    backup_dir = args.backup_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.model)), "draft_vocab_ru_backup"
    )

    if args.restore:
        hdr_bak = os.path.join(backup_dir, "header.bin")
        dv_bak = os.path.join(backup_dir, "orig_draft_vocab.bin")
        if not (os.path.isfile(hdr_bak) and os.path.isfile(dv_bak)):
            sys.exit(
                f"Backup files not found in {backup_dir} "
                "(need header.bin and orig_draft_vocab.bin)"
            )
        mf = model_file.ModelFile(args.model)
        off, size, _ = mf.sections["mtp/draft_vocab"]
        with open(hdr_bak, "rb") as f:
            hdr = f.read()
        with open(dv_bak, "rb") as f:
            dv = f.read()
        assert len(hdr) == 65536 and len(dv) == size
        with open(args.model, "r+b") as f:
            f.seek(0)
            f.write(hdr)
            f.seek(off)
            f.write(dv)
            f.flush()
            os.fsync(f.fileno())
        print(f"Restored original header and mtp/draft_vocab from {backup_dir}")
        return

    mf = model_file.ModelFile(args.model)
    if "mtp/draft_vocab" not in mf.sections:
        sys.exit(f"{args.model} has no mtp/draft_vocab section")
    off, size, old_sha = mf.sections["mtp/draft_vocab"]
    dv_raw = mf.read("mtp/draft_vocab")
    vocab = json.loads(mf.read("tokenizer/vocab.json").decode("utf-8"))
    inv = {v: k for k, v in vocab.items()}
    ids = list(struct.unpack(f"<{len(dv_raw) // 4}i", dv_raw))
    n_base = split_n_base(ids)
    base_set = set(ids[:n_base])
    tail_list = ids[n_base:]
    tail_set = set(tail_list)

    all_cyr = sorted(tid for tid, tok in inv.items() if is_cyrillic(decode_tok(tok)))
    missing_cyr = [tid for tid in all_cyr if tid not in base_set]
    in_tail_cyr = [tid for tid in missing_cyr if tid in tail_set]
    brand_new_cyr = [tid for tid in missing_cyr if tid not in tail_set]
    tail_cjk = [tid for tid in tail_list if tid in inv and is_cjk(decode_tok(inv[tid]))]

    print(f"Model: {args.model}")
    print(f"  total={len(ids)}, n_base={n_base}, tail={len(tail_list)}")
    print(
        f"  Cyrillic total={len(all_cyr)}, in n_base={len(all_cyr) - len(missing_cyr)}, "
        f"in tail={len(in_tail_cyr)}, missing completely={len(brand_new_cyr)}"
    )
    print(f"  CJK Han in tail available to swap out: {len(tail_cjk)}")

    if args.check:
        if not missing_cyr:
            print("Status: ALREADY PATCHED (all Cyrillic tokens are in n_base)")
        else:
            print(f"Status: UNPATCHED ({len(missing_cyr)} Cyrillic tokens not in n_base)")
        return

    if not missing_cyr:
        print("Already patched; nothing to do.")
        return

    if len(tail_cjk) < len(brand_new_cyr):
        sys.exit(
            f"Not enough CJK tail tokens ({len(tail_cjk)}) to swap for "
            f"{len(brand_new_cyr)} missing Cyrillic tokens"
        )

    drop_from_tail = set(tail_cjk[-len(brand_new_cyr) :]) | set(in_tail_cyr)
    new_base = sorted(base_set | set(missing_cyr))
    new_tail = sorted(tid for tid in tail_list if tid not in drop_from_tail)

    assert len(new_base) + len(new_tail) == len(ids)
    assert len(set(new_base) & set(new_tail)) == 0
    assert new_tail and new_tail[0] < new_base[-1], "Expected strict break between n_base and tail"

    new_ids = new_base + new_tail
    new_raw = struct.pack(f"<{len(new_ids)}i", *new_ids)
    new_sha = hashlib.sha256(new_raw).digest()
    old_sha_bytes = bytes.fromhex(old_sha) if isinstance(old_sha, str) else old_sha
    assert len(new_raw) == size

    os.makedirs(backup_dir, exist_ok=True)
    with open(args.model, "r+b") as f:
        hdr = bytearray(f.read(65536))
        pos = hdr.find(old_sha_bytes)
        if pos == -1 or hdr.find(old_sha_bytes, pos + 1) != -1:
            sys.exit("Error: could not uniquely locate mtp/draft_vocab SHA-256 in header")

        hdr_bak = os.path.join(backup_dir, "header.bin")
        dv_bak = os.path.join(backup_dir, "orig_draft_vocab.bin")
        if not os.path.exists(hdr_bak):
            with open(hdr_bak, "wb") as bf:
                bf.write(hdr)
        if not os.path.exists(dv_bak):
            with open(dv_bak, "wb") as bf:
                bf.write(dv_raw)

        hdr[pos : pos + 32] = new_sha
        f.seek(0)
        f.write(hdr)
        f.seek(off)
        f.write(new_raw)
        f.flush()
        os.fsync(f.fileno())

    mf2 = model_file.ModelFile(args.model)
    dv2 = mf2.read("mtp/draft_vocab")
    assert hashlib.sha256(dv2).digest() == new_sha
    ids2 = struct.unpack(f"<{len(dv2) // 4}i", dv2)
    nb2 = split_n_base(ids2)
    cyr_in_new_base = sum(
        1 for tid in ids2[:nb2] if tid in inv and is_cyrillic(decode_tok(inv[tid]))
    )
    print(
        f"SUCCESS: n_base {n_base} -> {nb2}, "
        f"Cyrillic in n_base: {cyr_in_new_base}/{len(all_cyr)}, tail={len(ids2) - nb2}"
    )
    print(f"Backups saved in: {backup_dir}")


if __name__ == "__main__":
    main()
