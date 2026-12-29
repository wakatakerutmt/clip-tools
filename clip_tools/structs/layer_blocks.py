from typing import Iterable, List, Tuple
import numpy as np
import pandas as pd
from .offscreen_attributes import process_offscreen_attributes
from .encode_blocks import decode_pixel_block

import struct


def _block_grid(offscreen: pd.Series):
    """The offscreen's attributes and its ``(num_cols, num_rows)`` of blocks."""
    PARAMETER_HEADER = "Parameter".encode("utf-16be")
    parameter_header_spec = struct.Struct(">II")

    attr_ds = process_offscreen_attributes(offscreen["Attribute"])
    header_index = (
        offscreen["Attribute"].index(PARAMETER_HEADER) + len(PARAMETER_HEADER) + 8
    )
    buff = offscreen["Attribute"][
        header_index : header_index + parameter_header_spec.size
    ]
    num_cols, num_rows = parameter_header_spec.unpack(buff)
    return attr_ds, num_cols, num_rows


def stored_blocks_box(
    block_indices: Iterable[int], offscreen: pd.Series
) -> Tuple[int, int, int, int]:
    """``(top, left, bottom, right)`` of the blocks a layer image stores, in
    the image that ``process_layer_blocks`` makes; ``(0, 0, 0, 0)`` when it
    stores none. A ``.clip`` keeps only the blocks with content, so the image
    is transparent outside this box."""
    attr_ds, num_cols, _ = _block_grid(offscreen)
    indices = np.fromiter(block_indices, dtype=np.int64)
    if indices.size == 0:
        return (0, 0, 0, 0)
    rows, cols = np.divmod(indices, num_cols)
    bh, bw = attr_ds.block_height, attr_ds.block_width
    return (
        min(int(rows.min()) * bh, attr_ds.height),
        min(int(cols.min()) * bw, attr_ds.width),
        min((int(rows.max()) + 1) * bh, attr_ds.height),
        min((int(cols.max()) + 1) * bw, attr_ds.width),
    )


# The init colour of a layer mask that shows the layer: the only one seen
# (#233), and the one compared with CSP.
WHITE_INIT_COLOR = 0xFFFFFFFF


def _white(attr_ds) -> bool:
    return attr_ds.has_init_color and attr_ds.init_color == WHITE_INIT_COLOR


def shows_unstored(offscreen: pd.Series) -> bool:
    """Whether the mask ``offscreen`` shows its layer where no block is stored
    (white init colour, #233)."""
    return _white(process_offscreen_attributes(offscreen["Attribute"]))


def process_layer_blocks(
    blocks: List[Tuple[int, bytes]], offscreen: pd.Series, mask: bool = False
) -> np.ndarray:
    """The image of ``offscreen`` from its stored ``blocks``. A ``.clip`` keeps
    only the blocks with content: the rest is 0, or, for a ``mask`` whose init
    colour is white, 255 (CSP shows the layer there, #233)."""
    attr_ds, num_cols, num_rows = _block_grid(offscreen)

    block_width = attr_ds.block_width
    block_height = attr_ds.block_height

    num_channels = attr_ds.num_channels

    if num_channels == 0:
        fill = 255 if mask and _white(attr_ds) else 0
        buffer = np.full(
            (num_rows * block_height, num_cols * block_width), fill, dtype=np.uint8
        )
    else:
        buffer = np.zeros(
            (num_rows * block_height, num_cols * block_width, 4), dtype=np.uint8
        )

    for block_idx, block_data in blocks:
        dt = np.dtype(np.uint8).newbyteorder("<")

        if num_channels == 0:
            shape = [block_height, block_width]
            main_img = np.frombuffer(block_data, dtype=dt).reshape(shape)  # .copy()
        elif num_channels == 1:
            # Gray with alpha (a gray layer, a brush pattern): the alpha
            # plane, then the gray plane. Kept as RGBA like a colour layer
            planes = np.frombuffer(block_data, dtype=dt).reshape(
                2, block_height, block_width
            )
            main_img = np.empty((block_height, block_width, 4), dtype=np.uint8)
            main_img[..., :3] = planes[1, ..., None]
            main_img[..., 3] = planes[0]
        else:
            # RGBA: decode via the shared codec (inverse of encode_pixel_block).
            main_img = decode_pixel_block(block_data, block_width, block_height)

        buffer[
            (block_idx // num_cols) * block_height : ((block_idx // num_cols) + 1)
            * block_height,
            (block_idx % num_cols) * block_width : ((block_idx % num_cols) + 1)
            * block_width,
        ] = main_img

    return buffer[: attr_ds.height, : attr_ds.width]
