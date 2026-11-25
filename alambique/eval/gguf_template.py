"""Reader for the `tokenizer.chat_template` in a GGUF file's metadata (stdlib only).

The eval must render the prompt with **the same template the server loaded**,
and that template lives in the file's own header. Reading the GGUF avoids
depending on a loose `.jinja` file next to it, which can drift from what is
actually being served.

Format (GGUF v2/v3, little-endian): magic `GGUF`, uint32 version, uint64
tensor_count, uint64 kv_count, then kv_count pairs of
`key (string) · type (uint32) · value`. Strings are `uint64 len + UTF-8 bytes`;
arrays are `uint32 type + uint64 n + values`. The header is read in order, and
the large tokenizer arrays (128k tokens) are skipped without materializing them.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import BinaryIO

CHAT_TEMPLATE_KEY = "tokenizer.chat_template"

# Fixed size per GGUF scalar type; STRING (8) and ARRAY (9) are variable.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9


class GGUFError(ValueError):
    """The file is not a readable GGUF (magic, version or truncated header)."""


def _read(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise GGUFError("truncated GGUF header")
    return data


def _u32(stream: BinaryIO) -> int:
    return struct.unpack("<I", _read(stream, 4))[0]


def _u64(stream: BinaryIO) -> int:
    return struct.unpack("<Q", _read(stream, 8))[0]


def _string(stream: BinaryIO) -> str:
    # Strict on purpose: this module produces a byte-exact sha256, and
    # `errors="replace"` would silently swap an invalid byte for U+FFFD, so the
    # sha would describe the replaced text. If it happens, it is a GGUF bug and
    # must surface.
    raw = _read(stream, _u64(stream))
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GGUFError("GGUF metadata string is not valid UTF-8") from exc


def _skip_value(stream: BinaryIO, value_type: int) -> None:
    if value_type == _STRING:
        stream.seek(_u64(stream), 1)
        return
    if value_type == _ARRAY:
        elem_type = _u32(stream)
        count = _u64(stream)
        if elem_type == _STRING:
            for _ in range(count):  # strings carry their own length: no block skip
                stream.seek(_u64(stream), 1)
        elif elem_type == _ARRAY:
            for _ in range(count):
                _skip_value(stream, _ARRAY)
        else:
            stream.seek(_FIXED_SIZE[elem_type] * count, 1)
        return
    if value_type not in _FIXED_SIZE:
        raise GGUFError(f"unknown metadata type: {value_type}")
    stream.seek(_FIXED_SIZE[value_type], 1)


def read_metadata_string(path: Path, key: str) -> str | None:
    """String value of `key` in the metadata; None if the key does not exist."""
    with Path(path).open("rb") as stream:
        if _read(stream, 4) != b"GGUF":
            raise GGUFError(f"{Path(path).name} does not start with the GGUF magic")
        version = _u32(stream)
        if version < 2:
            raise GGUFError(f"GGUF v{version} is not supported (the v1 header has another layout)")
        _u64(stream)  # tensor_count
        kv_count = _u64(stream)
        for _ in range(kv_count):
            name = _string(stream)
            value_type = _u32(stream)
            if name == key:
                if value_type != _STRING:
                    raise GGUFError(f"{key} is not a string (type {value_type})")
                return _string(stream)
            _skip_value(stream, value_type)
    return None


_STOP_ID_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id")
_TOKENS_KEY = "tokenizer.ggml.tokens"
_INT_TYPES = {4: "<I", 5: "<i"}  # uint32, int32


def _kv(stream: BinaryIO):
    """Walk the header: (key, type) per pair; the caller reads or skips the value."""
    if _read(stream, 4) != b"GGUF":
        raise GGUFError("does not start with the GGUF magic")
    if _u32(stream) < 2:
        raise GGUFError("GGUF v1 is not supported")
    _u64(stream)  # tensor_count
    for _ in range(_u64(stream)):
        yield _string(stream), _u32(stream)


def read_stop_strings(path: Path) -> tuple[str, ...]:
    """End-of-turn texts (eos and, if present, eot) from the GGUF vocabulary.

    The completions-mode runner used to stop only at `<|im_end|>` (ChatML); a base
    model with another end-of-turn token (Granite: `<|end_of_text|>`) generated up
    to the limit. Empty if the GGUF has no vocabulary. Two passes, because the
    ids come after the vocabulary in the header.
    """
    ids: dict[str, int] = {}
    with Path(path).open("rb") as stream:
        for name, value_type in _kv(stream):
            if name in _STOP_ID_KEYS and value_type in _INT_TYPES:
                ids[name] = struct.unpack(_INT_TYPES[value_type], _read(stream, 4))[0]
            else:
                _skip_value(stream, value_type)
    wanted = [ids[k] for k in _STOP_ID_KEYS if k in ids]
    if not wanted:
        return ()
    found: dict[int, str] = {}
    with Path(path).open("rb") as stream:
        for name, value_type in _kv(stream):
            if name != _TOKENS_KEY or value_type != _ARRAY:
                _skip_value(stream, value_type)
                continue
            elem_type, count = _u32(stream), _u64(stream)
            if elem_type != _STRING:
                raise GGUFError(f"{_TOKENS_KEY} is not an array of strings")
            for i in range(count):
                if i in wanted:
                    found[i] = _string(stream)
                else:
                    stream.seek(_u64(stream), 1)
            break
    return tuple(dict.fromkeys(found[i] for i in wanted if i in found))


def read_chat_template(path: Path) -> str:
    """`tokenizer.chat_template` from the GGUF; a clear error if the file has none."""
    template = read_metadata_string(path, CHAT_TEMPLATE_KEY)
    if template is None:
        raise GGUFError(f"{Path(path).name} has no {CHAT_TEMPLATE_KEY} in its metadata")
    return template


def template_sha256(template: str) -> str:
    """Template identity: it is what parity between models is checked against."""
    return hashlib.sha256(template.encode("utf-8")).hexdigest()
