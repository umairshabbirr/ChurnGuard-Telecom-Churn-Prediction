"""DataLoader hierarchy: CSVLoader and JSONLoader override load()."""
import csv
import json
import logging
import os

from .models import Subscriber, UsageRecord, ComplaintRecord

log = logging.getLogger("churnguard")


def _num(raw):
    """Convert a raw cell to float; '', '-', '–', None become None (missing)."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return raw
    text = str(raw).strip().replace("\u2212", "-")   # unicode minus -> ASCII
    if text in {"", "-", "\u2013", "NA", "NaN", "nan"}:
        return None
    return float(text)


class DataLoader:
    """Base class: shared validation, duplicate detection and error log."""

    def __init__(self, path):
        self._path = path
        self._errors = []          # (record_ref, reason)

    @property
    def errors(self):
        return list(self._errors)

    def load(self):
        raise NotImplementedError("subclasses must override load()")

    def _check_file(self):
        if not os.path.exists(self._path):
            raise FileNotFoundError(self._path)
        if os.path.getsize(self._path) == 0:
            raise ValueError(f"empty file: {self._path}")

    def _build(self, rows):
        """Turn raw dict rows into Subscriber objects, skipping bad ones."""
        subscribers, seen = [], set()
        for i, row in enumerate(rows, start=1):
            ref = row.get("id", f"row {i}") if isinstance(row, dict) else f"row {i}"
            try:
                sid = str(row["id"]).strip()
                if sid in seen:
                    raise ValueError(f"duplicate subscriber ID {sid}")
                usage = UsageRecord(_num(row.get("call_drops")), _num(row.get("tenure_months")))
                comp = ComplaintRecord(_num(row.get("complaints")))
                label = (row.get("label") or "").strip() or None
                subscribers.append(Subscriber(sid, usage, comp, label))
                seen.add(sid)
            except (KeyError, ValueError, TypeError) as exc:
                self._errors.append((ref, str(exc)))
                log.warning("skipped %s: %s", ref, exc)
        return subscribers


class CSVLoader(DataLoader):
    def load(self):
        self._check_file()
        with open(self._path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        return self._build(rows)


class JSONLoader(DataLoader):
    """Accepts a JSON array, or JSON Lines (one object per line)."""

    def load(self):
        self._check_file()
        with open(self._path, encoding="utf-8") as fh:
            text = fh.read()
        try:
            data = json.loads(text)
            rows = data if isinstance(data, list) else [data]
        except json.JSONDecodeError:
            rows = []
            for n, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    self._errors.append((f"line {n}", f"malformed JSON: {exc.msg}"))
                    log.warning("skipped line %d: malformed JSON", n)
        return self._build(rows)
