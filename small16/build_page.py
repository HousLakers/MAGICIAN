"""Embed visual data in a standalone HTML file."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    template = Path(__file__).with_name("dashboard.html").read_text()
    args.output.write_text(template.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")))
