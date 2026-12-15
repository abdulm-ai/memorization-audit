"""kaggle/remote.py's guards, with Kaggle's CLI replaced: nothing here touches the network."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("remote", Path(__file__).parent.parent / "kaggle" / "remote.py")
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)


def fake_cli(push: str = "", results_part: int | None = None):
    def kaggle(*args, **_):
        if args[:2] == ("kernels", "pull"):
            t = Path(args[args.index("-p") + 1])
            (t / "kernel-metadata.json").write_text(json.dumps({"code_file": "memaudit-grid.ipynb"}))
        if args[:2] == ("kernels", "push"):
            return push
        if args[:2] == ("kernels", "output"):
            with zipfile.ZipFile(Path(args[args.index("-p") + 1]) / "results.zip", "w") as z:
                z.writestr("notes.json", json.dumps([f"part {results_part}", "another note"]))
        return ""
    return kaggle


def test_a_refused_push_is_not_a_start(monkeypatch, capsys):
    monkeypatch.setattr(remote, "kaggle", fake_cli("Kernel push error: Maximum weekly GPU quota of 30.00 hours reached."))
    with pytest.raises(SystemExit, match="part 18 not started.*quota"):
        remote.run("someone", 18)
    assert "started, about" not in capsys.readouterr().out


def test_an_accepted_push_is(monkeypatch, capsys):
    monkeypatch.setattr(remote, "kaggle", fake_cli("Kernel version 20 successfully pushed."))
    remote.run("someone", 18)
    assert "part 18: started" in capsys.readouterr().out


def test_fetch_refuses_another_parts_results(monkeypatch, tmp_path):
    monkeypatch.setattr(remote, "kaggle", fake_cli(results_part=17))
    with pytest.raises(SystemExit, match="part 17's, not part 18's"):
        remote.fetch("someone", 18, tmp_path)
    assert not (tmp_path / "part18" / "results.zip").exists()
    assert (remote.fetch("someone", 17, tmp_path) / "results.zip").exists()
