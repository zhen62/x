#!/usr/bin/env python3
"""Preflight the frozen package without loading GPU models."""

from pathlib import Path
import socket

from offline_runtime import ASSETS, ROOT, enforce_offline_startup


def main():
    enforce_offline_startup()
    try:
        socket.create_connection(("example.com", 80))
    except RuntimeError as error:
        if "network access prohibited" not in str(error):
            raise
    else:
        raise RuntimeError("network guard did not block a connection attempt")

    source = (ROOT / "official_interface.py").read_text(encoding="utf-8")
    runner = (ROOT / "submission_runner.py").read_text(encoding="utf-8")
    assert "strict_oof_predictions" not in source + runner
    assert "fold0_best.pt" not in source + runner
    assert "fold1_best.pt" not in source + runner
    assert "fold2_best.pt" not in source + runner
    assert "fold4_best.pt" not in source + runner
    assert len(ASSETS) == 9
    print("B39 package integrity: PASS")


if __name__ == "__main__":
    main()
