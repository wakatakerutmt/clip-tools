# clip-tools

A Python library for parsing and exporting layers from CLIP Studio Paint files (`.clip` and `.psd`), built for anime production workflows.

## Features

- Parse CLIP Studio Paint binary file format and PSD files
- Extract and composite layer hierarchies
- Export organized layers by production type (genga, layout, background, camera, etc.)
- Gradio web interface for interactive use

## Installation

```bash
uv add clip-tools
```

Or for development:

```bash
git clone https://github.com/AnimeOps/clip-tools-anime.git
cd clip-tools-anime
uv sync
```

## Usage

### As a library

```python
from clip_tools import ClipImage

# Parse a CLIP Studio Paint file
image = ClipImage.open("path/to/file.clip")

# Composite it like psd-tools' PSDImage
image.composite(force=True).save("out.png")
```

## Requirements

- Python 3.9+

## License

MIT
