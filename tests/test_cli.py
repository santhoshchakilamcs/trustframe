import json

import pandas as pd
import pytest

from trustframe.cli import main


@pytest.fixture
def csv_file(tmp_path):
    n = 60
    df = pd.DataFrame(
        {
            "id": range(n),
            "value": [-999 if i < 10 else float(i) for i in range(n)],
            "constant": 1,
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_scan_prints_report_and_exit_code_follows_fail_on(csv_file, capsys):
    assert main(["scan", csv_file]) == 0
    out = capsys.readouterr().out
    assert "QualityReport" in out and "placeholder" in out and "constant" in out
    assert main(["scan", csv_file, "--fail-on", "low"]) == 1
    assert main(["scan", csv_file, "--fail-on", "high"]) == 0
    assert main(["scan", csv_file, "--fail-on", "never"]) == 0


def test_scan_json_output(csv_file, capsys):
    assert main(["scan", csv_file, "--json"]) == 0
    issues = json.loads(capsys.readouterr().out)
    kinds = {i["kind"] for i in issues}
    assert {"placeholder", "constant"} <= kinds
    assert all(set(i) == {"severity", "kind", "column", "message"} for i in issues)


def test_checks_option_limits_the_report(csv_file, capsys):
    assert main(["scan", csv_file, "--checks", "constant"]) == 0
    out = capsys.readouterr().out
    assert "constant" in out and "placeholder" not in out
    assert main(["scan", csv_file, "--checks", "nope"]) == 2
    assert "unknown checks" in capsys.readouterr().err


def test_id_columns_option_reaches_the_scan(tmp_path, capsys):
    df = pd.DataFrame({"group": ["a", "b"] * 30, "amount": [1.0] * 60})
    path = tmp_path / "pairs.csv"
    df.to_csv(path, index=False)
    assert main(["scan", str(path)]) == 0
    assert "apart from their ID" not in capsys.readouterr().out
    assert main(["scan", str(path), "--id-columns", "group"]) == 0
    assert "apart from their ID" in capsys.readouterr().out


def test_unreadable_file_is_a_message_not_a_traceback(tmp_path, capsys):
    assert main(["scan", str(tmp_path / "missing.csv")]) == 2
    assert "file not found" in capsys.readouterr().err
    bad = tmp_path / "broken.csv"
    bad.write_text("")  # empty file: pandas raises EmptyDataError
    assert main(["scan", str(bad)]) == 2
    assert "cannot read" in capsys.readouterr().err
