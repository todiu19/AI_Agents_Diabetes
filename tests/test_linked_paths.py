"""The linked project must not depend on the terminal working directory."""
import json
import subprocess
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import ROOT, KG_RAG_ROOT, external_module

def test_external_paths_work_from_another_directory(tmp_path):
    run=subprocess.run([sys.executable,str(ROOT/'check_links.py')],cwd=tmp_path,
                       capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    result=json.loads(run.stdout)
    assert result['model_checksum']=='unchanged'
    assert not result['local_model_copy'] and not result['local_kg_copy']
    assert not result['retrained'] and not result['rebuilt_kb']

def test_prevent_cross_assignment_module_reuse(tmp_path):
    external_module('config',KG_RAG_ROOT)
    (tmp_path/'config.py').write_text('PROJECT="wrong"')
    with pytest.raises(RuntimeError,match='trộn các bài'):
        external_module('config',tmp_path)
