import csv
import json
import os
from typing import Any, Dict


class RoutingShardWriter:
    """
    Простой writer для маршрутов в CSV.

    Текущее поведение:
    - один файл на split;
    - между текстами (sample_id) добавляется пустая строка.
    """

    def __init__(
        self,
        output_dir: str,
        file_prefix: str,
        output_format: str = "csv",
        shard_size: int = 0,
    ):
        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.output_format = str(output_format).lower()
        if self.output_format != "csv":
            raise ValueError("RoutingShardWriter now supports only CSV output")
        _ = shard_size  # kept for backward-compatible constructor signature
        self.total_records = 0
        self._last_sample_id = None

        os.makedirs(self.output_dir, exist_ok=True)
        file_name = f"{self.file_prefix}.csv"
        file_path = os.path.join(self.output_dir, file_name)
        self.current_file = open(file_path, "w", encoding="utf-8", newline="")
        self.current_csv_writer = None

    @staticmethod
    def _to_csv_cell(value: Any) -> Any:
        # list/dict сохраняем JSON-строкой, чтобы не терять структуру в CSV-ячейке.
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False)
        # Поддержка scalar-типов вроде numpy через `.item()`.
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        return value

    def _to_csv_row(self, record: Dict[str, Any]) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for key, value in record.items():
            row[key] = self._to_csv_cell(value)
        return row

    def write(self, record: Dict[str, Any]) -> None:
        row = self._to_csv_row(record)
        if self.current_csv_writer is None:
            fieldnames = list(row.keys())
            self.current_csv_writer = csv.DictWriter(self.current_file, fieldnames=fieldnames)
            self.current_csv_writer.writeheader()

        current_sample_id = row.get("sample_id")
        if (
            self._last_sample_id is not None
            and current_sample_id is not None
            and current_sample_id != self._last_sample_id
        ):
            self.current_file.write("\n")

        self.current_csv_writer.writerow(row)
        self._last_sample_id = current_sample_id
        self.total_records += 1

    def close(self) -> None:
        if self.current_file:
            self.current_file.close()
            self.current_file = None
            self.current_csv_writer = None
