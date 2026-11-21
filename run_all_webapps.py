#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chạy đồng thời cả hai trang web local:
- Dự đoán liên kết (Temporal Link Prediction): http://127.0.0.1:5000/
- Phân tích & trực quan hóa đồ thị:          http://127.0.0.1:5001/

Mỗi app chạy trong một tiến trình riêng (web_graph_analysis.py cần thời gian
tiền tính toán metric trước khi sẵn sàng). Nhấn Ctrl+C để dừng cả hai.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def start_process(cmd: list[str], name: str) -> subprocess.Popen:
    # Inherit stdio so logs from both servers are visible in one terminal.
    return subprocess.Popen(cmd, cwd=str(ROOT))


def stop_process(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Chạy đồng thời 2 trang web (dự đoán liên kết + phân tích đồ thị)")
    parser.add_argument("--host", default="127.0.0.1", help="Host bind cho cả hai server (mặc định: 127.0.0.1)")
    parser.add_argument("--link-port", type=int, default=5000, help="Cổng trang dự đoán liên kết (mặc định: 5000)")
    parser.add_argument("--graph-port", type=int, default=5001, help="Cổng trang phân tích đồ thị (mặc định: 5001)")
    parser.add_argument("--python", default=sys.executable, help="Trình thông dịch Python dùng để chạy (mặc định: python hiện tại)")
    args = parser.parse_args()

    if args.link_port == args.graph_port:
        print("Lỗi: --link-port và --graph-port phải khác nhau.", file=sys.stderr)
        return 2

    link_cmd = [args.python, "web_app_link_prediction.py", "--host", args.host, "--port", str(args.link_port)]
    graph_cmd = [args.python, "web_graph_analysis.py", "--host", args.host, "--port", str(args.graph_port)]

    link_url = f"http://{args.host}:{args.link_port}/"
    graph_url = f"http://{args.host}:{args.graph_port}/"

    print("Đang khởi động cả hai trang web...")
    print(f"- Dự đoán liên kết : {link_url}")
    print(f"- Phân tích đồ thị : {graph_url} (cần thời gian tiền tính toán metric trước khi sẵn sàng)")
    print("Nhấn Ctrl+C để dừng cả hai.\n", flush=True)

    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        # Start graph app early (precomputation) and link app in parallel.
        p_graph = start_process(graph_cmd, "graph")
        procs.append(("Phân tích đồ thị", p_graph))
        p_link = start_process(link_cmd, "link")
        procs.append(("Dự đoán liên kết", p_link))

        while True:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"\n[{name}] đã dừng (exit code {code}). Đang dừng tiến trình còn lại...")
                    raise RuntimeError(f"{name} exited with code {code}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nĐang dừng cả hai trang web...")
    except RuntimeError:
        pass
    finally:
        # Stop in reverse order.
        for name, proc in reversed(procs):
            stop_process(proc, name)
        # Small grace period for port release.
        time.sleep(0.5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())