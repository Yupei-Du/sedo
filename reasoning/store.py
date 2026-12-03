"""Small file operations shared by preparation and training."""

from bisect import bisect_left
import gzip
import hashlib
import json
from pathlib import Path


def seed_for(*parts):
    return int.from_bytes(
        hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).digest()[:8],
        "big",
    )


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def records(path):
    path = Path(path)
    files = (
        sorted([*path.glob("*.jsonl"), *path.glob("*.jsonl.gz")])
        if path.is_dir()
        else [path]
    )
    if not files:
        raise ValueError(f"no structured JSONL files in {path}")
    for file in files:
        opener = gzip.open if file.suffix == ".gz" else open
        with opener(file, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def write_records(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_arrow(path, rows, features):
    """Stream bounded batches to an Arrow file readable by datasets.Dataset."""
    from datasets.arrow_writer import ArrowWriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with ArrowWriter(
        path=str(temp), features=features, writer_batch_size=256
    ) as writer:
        for row in rows:
            writer.write(row)
        writer.finalize()
    temp.replace(path)


def open_arrow(path):
    from datasets import Dataset

    return Dataset.from_file(str(path))


def merge_arrow(path, sources):
    """Concatenate Arrow batches in source order without decoding token lists."""
    import pyarrow as pa

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with pa.OSFile(str(temporary), "wb") as sink:
        with pa.memory_map(str(sources[0]), "r") as first:
            schema = pa.ipc.open_stream(first).schema
        with pa.ipc.new_stream(sink, schema) as writer:
            for source in sources:
                with pa.memory_map(str(source), "r") as stream:
                    reader = pa.ipc.open_stream(stream)
                    if not reader.schema.equals(schema, check_metadata=True):
                        raise ValueError(f"Arrow schema changed: {source}")
                    for batch in reader:
                        writer.write_batch(batch)
    temporary.replace(path)


def write_selected_arrow(path, dataset, indices):
    """Write sorted selected rows in bounded Arrow batches, preserving features."""
    import pyarrow as pa

    if dataset._indices is not None:
        raise ValueError("selection expects the original Arrow row order")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    table = dataset.data.table
    with pa.OSFile(str(temporary), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            offset, end = 0, 0
            # Table.take combines large nested columns on every call. Select only
            # within each original batch so each source row is read at most once.
            for batch in table.to_batches():
                start = end
                end = bisect_left(indices, offset + batch.num_rows, lo=start)
                if start < end:
                    relative = pa.array(
                        [int(i) - offset for i in indices[start:end]],
                        type=pa.int64(),
                    )
                    writer.write_batch(batch.take(relative))
                offset += batch.num_rows
    temporary.replace(path)
