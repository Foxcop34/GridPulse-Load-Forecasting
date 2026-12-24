"""GridPulse Pro HTTP API & SPA Server."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

BACKEND_DIR = Path(__file__).resolve().parent
APP_ROOT = BACKEND_DIR.parent
WORKSPACE_ROOT = APP_ROOT.parent
DATA_RAW_DIR = WORKSPACE_ROOT / "data" / "raw"
FRONTEND_DIR = APP_ROOT / "frontend"

sys.path.insert(0, str(BACKEND_DIR))

from data_pipeline import list_available_datasets, load_dataset
from models import TrainedArena, run_whatif_scenario, train_model_arena

STATE: Dict[str, TrainedArena | None] = {
    "arena": None,
}


def ensure_arena(dataset_name: str = "household_power_consumption_days.csv", show_days: int = 30) -> TrainedArena:
    csv_path = DATA_RAW_DIR / dataset_name
    if not csv_path.exists():
        raise FileNotFoundError(f"找不到数据集：{dataset_name}")
    raw_df, is_multi, profile = load_dataset(csv_path)
    arena = train_model_arena(dataset_name, raw_df, is_multi, profile, show_days=show_days)
    STATE["arena"] = arena
    return arena


class GridPulseHandler(BaseHTTPRequestHandler):
    def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _text(self, text: str, ctype: str, status: int = HTTPStatus.OK, filename: str | None = None) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
            self._text(html, "text/html; charset=utf-8")
            return

        if parsed.path == "/api/datasets":
            self._json({"datasets": list_available_datasets(DATA_RAW_DIR)})
            return

        if parsed.path == "/api/arena/latest":
            if STATE["arena"] is None:
                try:
                    ensure_arena()
                except Exception as exc:
                    self._json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
            self._json(STATE["arena"].summary_payload)
            return

        if parsed.path == "/api/export":
            arena = STATE["arena"]
            if arena is None:
                self._json({"error": "尚无预测结果"}, HTTPStatus.BAD_REQUEST)
                return
            qs = parse_qs(parsed.query)
            s_d = qs.get("start", [""])[0]
            e_d = qs.get("end", [""])[0]
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["Time", "Actual_kW", "Ensemble_P50_kW", "P10_Lower_kW", "P90_Upper_kW", "Error_kW", "APE_%"])
            for r in arena.summary_payload["records"]:
                day = r["time"][:10]
                if s_d and day < s_d:
                    continue
                if e_d and day > e_d:
                    continue
                w.writerow([r["time"], r["actual"], r["ensemble"], r["p10"], r["p90"], r["error"], r["ape"]])
            self._text(buf.getvalue(), "text/csv; charset=utf-8", filename=f"gridpulse_{arena.dataset_name}")
            return

        self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._json({"error": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/arena/run":
            try:
                ds = body.get("dataset", "household_power_consumption_days.csv")
                days = int(body.get("showDays", 30))
                arena = ensure_arena(ds, show_days=days)
                self._json(arena.summary_payload)
            except Exception as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/simulate":
            arena = STATE["arena"]
            if arena is None:
                self._json({"error": "请先运行模型训练"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                res = run_whatif_scenario(
                    arena,
                    temp_delta=float(body.get("tempDelta", 0.0)),
                    humidity_delta=float(body.get("humidityDelta", 0.0)),
                    rain_override=body.get("rainOverride", None),
                    holiday_override=body.get("holidayOverride", None),
                    season=str(body.get("season", "summer")),
                    horizon_hours=int(body.get("horizonHours", 72)),
                )
                self._json(res)
            except Exception as exc:
                self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/datasets/upload":
            name = Path(body.get("filename", "")).name
            content = body.get("content", "")
            if not name.lower().endswith(".csv") or not content:
                self._json({"error": "请上传有效的 CSV 文件"}, HTTPStatus.BAD_REQUEST)
                return
            (DATA_RAW_DIR / name).write_text(content, encoding="utf-8")
            self._json({"ok": True, "datasets": list_available_datasets(DATA_RAW_DIR)})
            return

        self._json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8080"))
    print("GridPulse Pro: warming up Multi-Model Arena + P10/P90 Quantile Bounds...", flush=True)
    ensure_arena("household_power_consumption_days.csv", show_days=30)
    server = ThreadingHTTPServer((host, port), GridPulseHandler)
    print(f"GridPulse Pro running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
