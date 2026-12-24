"""Run retained KG CLI tools with the root project environment."""
# Công cụ CLI gọi lại các lệnh quản trị (restore/build/export) trực tiếp tại thư mục KG_RAG_ROOT.
import argparse
import os
import subprocess
import sys
from runtime import KG_RAG_ROOT

parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["restore", "build", "export"])
args = parser.parse_args()
commands = {
    "restore": ["export_kb.py", "--restore", "exports/kb_graph.json"],
    "build": ["prepare.py", "--fetch", "--export"],
    "export": ["export_kb.py"],
}
subprocess.run([sys.executable, *commands[args.action]], cwd=KG_RAG_ROOT,
               env=os.environ.copy(), check=True)
