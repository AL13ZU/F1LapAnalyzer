"""
Entry point wrapper for f1_telemetry_dashboard.
"""
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
for p in [current_dir, parent_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from app import app, server

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
