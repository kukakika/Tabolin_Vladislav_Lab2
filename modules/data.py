"""Чтение и сохранение CSV варианта 30 с сохранением исходных записей."""

import csv
from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ENCODING = "cp1251"
DELIMITER = ","
TARGET = "rent_rub"
RANDOM_STATE = 42


@dataclass
class RawCsv:
    columns: list[str]
    rows: list[tuple[str, ...]]
    records: list[bytes]
    header: bytes

    def frame(self, indices=None):
        rows = self.rows if indices is None else [self.rows[i] for i in indices]
        return pd.DataFrame(rows, columns=self.columns)

    def save_subset(self, path, indices):
        Path(path).write_bytes(self.header + b"".join(self.records[i] for i in indices))

    def save_predictions(self, path, predictions):
        if "predict" in self.columns or len(predictions) != len(self.records):
            raise ValueError("Ожидается один прогноз на каждую строку и свободная колонка predict")

        def append_field(record, field):
            content = record.rstrip(b"\r\n")
            newline = record[len(content):]
            return content + DELIMITER.encode("ascii") + field + newline

        output = [append_field(self.header, b"predict")]
        output.extend(
            append_field(record, format(value, ".17g").encode("ascii"))
            for record, value in zip(self.records, predictions, strict=True)
        )
        Path(path).write_bytes(b"".join(output))


def read_raw_csv(path):
    """Разбирает значения для модели и сохраняет байты каждой CSV-записи."""
    source = Path(path)
    with source.open("r", encoding=ENCODING, newline="") as stream:
        text = stream.read()
    lines = list(io.StringIO(text, newline=""))
    reader = csv.reader(lines, delimiter=DELIMITER, strict=True)
    columns = next(reader, None)
    if not columns or len(set(columns)) != len(columns) or TARGET not in columns:
        raise ValueError(f"{source}: не найдена однозначная CSV-схема с колонкой {TARGET}")
    header = "".join(lines[:reader.line_num]).encode(ENCODING)
    previous_line = reader.line_num
    rows, records = [], []
    for row in reader:
        if len(row) != len(columns):
            raise ValueError(f"{source}: неверное число полей у записи до строки {reader.line_num}")
        rows.append(tuple(row))
        records.append("".join(lines[previous_line:reader.line_num]).encode(ENCODING))
        previous_line = reader.line_num
    return RawCsv(columns, rows, records, header)


def read_target(frame):
    """Читает фактическую цену как число в рублях для обучения и метрик."""
    target = pd.to_numeric(frame[TARGET], errors="raise")
    if not np.isfinite(target.to_numpy(dtype=float)).all():
        raise ValueError(f"В колонке {TARGET} есть пустые или бесконечные значения")
    return target


def split_raw_rows(raw):
    """Удаляет только точные дубли и пустой таргет, затем делит по ID объявления."""
    target_column = raw.columns.index(TARGET)
    id_column = raw.columns.index("listing_id")
    seen = set()
    eligible, groups = [], []
    duplicates, empty_targets = 0, 0
    for index, record in enumerate(raw.rows):
        if record in seen:
            duplicates += 1
            continue
        seen.add(record)
        if not record[target_column].strip():
            empty_targets += 1
            continue
        eligible.append(index)
        listing_id = record[id_column].strip()
        groups.append(listing_id if listing_id else f"missing-listing-{index}")

    eligible = np.asarray(eligible)
    groups = np.asarray(groups)
    remaining, test = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
        .split(eligible, groups=groups)
    )
    train_relative, valid_relative = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
        .split(eligible[remaining], groups=groups[remaining])
    )
    parts = {
        "train": np.sort(eligible[remaining[train_relative]]),
        "validation": np.sort(eligible[remaining[valid_relative]]),
        "test": np.sort(eligible[test]),
    }
    counts = {
        "Исходных строк": len(raw.rows),
        "Точных дублей": duplicates,
        "Пустой таргет после удаления дублей": empty_targets,
    }
    return parts, counts
