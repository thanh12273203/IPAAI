import json
from pathlib import Path
from typing import Any, Dict, Iterator


def iter_metadata_records(path: Path) -> Iterator[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    chunk_size = 1024 * 1024
    with path.open('r', encoding='utf-8') as handle:
        buffer = ''
        position = 0
        ended = False

        def fill() -> None:
            nonlocal buffer, position, ended
            chunk = handle.read(chunk_size)
            buffer = buffer[position:] + chunk
            position = 0
            ended = not chunk

        def trim() -> None:
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position] in ' \t\r\n':
                    position += 1

                if position < len(buffer) or ended:
                    return

                fill()

        trim()
        if not buffer.startswith('[', position):
            raise ValueError(f"Expected a JSON array in {path}.")

        position += 1
        trim()
        if buffer.startswith(']', position):
            position += 1
        else:
            while True:
                while True:
                    try:
                        record, end = decoder.raw_decode(buffer, position)
                        break
                    except json.JSONDecodeError as error:
                        if ended:
                            raise ValueError(f"Invalid JSON table: {path}") from error

                        fill()

                if not isinstance(record, dict):
                    raise ValueError(f"Expected a record object in {path}.")

                yield record
                position = end
                trim()
                if buffer.startswith(']', position):
                    position += 1
                    break

                if not buffer.startswith(',', position):
                    raise ValueError(f"Expected a comma or closing bracket in {path}.")

                position += 1
                trim()

        trim()
        if position < len(buffer):
            raise ValueError(f"Unexpected content after JSON array in {path}.")
