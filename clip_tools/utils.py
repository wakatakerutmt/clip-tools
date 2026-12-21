import numpy as np
from PIL import Image
from typing import Tuple, Any
import struct


def read_binary_spec(
    binary_str: bytes, spec: struct.Struct, pos: int
) -> Tuple[Any, int]:
    buff = binary_str[pos : pos + spec.size]
    pos += spec.size
    return spec.unpack_from(buff), pos


def arr_to_pil(arr: np.ndarray) -> Image.Image:
    if len(arr.shape) == 2:
        return Image.fromarray(arr, "L")
    elif arr.shape[2] == 4:
        return Image.fromarray(arr, "RGBA")
    elif arr.shape[2] == 2:
        return Image.fromarray(arr, "LA")
    else:
        raise Exception("Unsupported image format")
