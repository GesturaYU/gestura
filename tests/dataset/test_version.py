"""Tests for dataset versions (GES-85) on synthetic sessions."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from gestura.dataset import version as dv
from gestura.dataset.validate import validate_path
from gestura.processing.synthetic import make_synthetic_session

CREATED = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
FILES = {"session.json", "trials.csv", "events.ndjson", "receivers/rx1.ndjson"}


def _edit_session(folder, **changes):
    path = Path(folder) / "session.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    s.update(changes)
    path.write_text(json.dumps(s, indent=2), encoding="utf-8")


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Two valid sessions: P1 in campus room R1 with one failed trial, P5 in residential room R5."""
    root = tmp_path_factory.mktemp("template")
    make_synthetic_session(root, failed={3: "wrong_gesture"},
                           start_utc=datetime(2026, 12, 8, 16, 0, tzinfo=timezone.utc))
    second = make_synthetic_session(root, seed=1, start_utc=datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc))
    _edit_session(second, participant_code="P5", recorder_code="P5", recorder_in_room=False,
                  other_people_present=False, other_people_count=0, room_id="R5", room_type="residential")
    return root


@pytest.fixture
def root(template, tmp_path):
    target = tmp_path / "Gestura CSI Recordings"
    shutil.copytree(template, target)
    return target


def _folders(root):
    return sorted(p for p in (root / "sessions").iterdir() if p.is_dir())


def test_version_lists_whole_sessions_with_their_checksums(root):
    m = dv.build_version(root, "csi-v1", CREATED)
    assert m["dataset_version"] == "csi-v1"
    assert m["created_utc"] == "2026-12-12T12:00:00Z"
    assert m["schema_versions"] == ["1.1.0"]
    assert m["excluded"] == []
    assert [s["participant_code"] for s in m["sessions"]] == ["P1", "P5"]  # by start time
    for s in m["sessions"]:
        assert {f["path"] for f in s["files"]} == FILES
        for f in s["files"]:
            data = (root / "sessions" / s["folder"] / f["path"]).read_bytes()
            assert f["sha256"] == hashlib.sha256(data).hexdigest()
            assert f["bytes"] == len(data)
    assert m["sessions"][0]["accepted_trials"] == {"push": 2, "slow_wave": 2, "fast_wave": 1, "no_gesture": 2}
    assert m["sessions"][0]["failed_trials"]["fast_wave"] == 1
    assert m["content_sha256"] == dv.content_sha256(m["sessions"])


def test_the_same_files_give_the_same_content_hash(root, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    assert dv.build_version(root, "a")["content_sha256"] == dv.build_version(copy, "b")["content_sha256"]


def test_os_metadata_files_are_not_part_of_a_session(root):
    first = _folders(root)[0]
    before = dv.session_files(first)
    (first / ".DS_Store").write_bytes(b"x")
    (first / "receivers" / "._rx1.ndjson").write_bytes(b"x")
    assert dv.session_files(first) == before


def test_failing_session_is_listed_with_the_reason_and_left_out(root):
    bad = _folders(root)[1]
    (bad / "trials.csv").unlink()
    m = dv.build_version(root, "csi-v1", CREATED)
    assert [s["folder"] for s in m["sessions"]] == [_folders(root)[0].name]
    assert m["excluded"][0]["folder"] == bad.name
    assert m["excluded"][0]["reason"] == "validator_errors"
    assert any("trials.csv" in d for d in m["excluded"][0]["details"])


def test_dry_run_is_left_out(root):
    _edit_session(_folders(root)[1], collection_tool_version="dry-run abc1234")
    m = dv.build_version(root, "csi-v1", CREATED)
    assert len(m["sessions"]) == 1
    assert m["excluded"][0]["reason"] == "dry_run"


def test_session_below_nfr09_is_left_out(tmp_path):
    root = tmp_path / "data"
    make_synthetic_session(root)
    make_synthetic_session(root, seed=1, drop_ids=range(5, 10_000, 10),  # 10 % loss
                           start_utc=datetime(2026, 12, 9, 9, 0, tzinfo=timezone.utc))
    m = dv.build_version(root, "csi-v1", CREATED)
    assert len(m["sessions"]) == 1
    assert m["excluded"][0]["reason"] == "nfr09_not_met"
    assert "rx1" in m["excluded"][0]["details"][0]
    assert "rx1" in dv.summary_markdown(m).split("## Sessions left out")[1]


def test_no_version_without_a_usable_session(root):
    for folder in _folders(root):
        (folder / "trials.csv").unlink()
    with pytest.raises(dv.VersionError, match="no session can be used"):
        dv.build_version(root, "csi-v1", CREATED)


@pytest.mark.parametrize("name", ["", "CSI-v1", "csi v1", "../csi-v1", "-csi"])
def test_version_name_is_checked(root, name):
    with pytest.raises(dv.VersionError, match="version name"):
        dv.build_version(root, name, CREATED)


def test_version_file_is_written_once_and_never_changed(root):
    m = dv.build_version(root, "csi-v1", CREATED)
    path = dv.write_version(root, m)
    assert path == root / "versions" / "csi-v1.json"
    assert json.loads(path.read_text(encoding="utf-8")) == m
    with pytest.raises(dv.VersionError, match="never changed"):
        dv.write_version(root, m)


def test_version_file_is_refused_inside_the_repository(root, monkeypatch):
    monkeypatch.setattr(dv, "REPO_ROOT", root.parent)
    with pytest.raises(dv.VersionError, match="inside the repository"):
        dv.write_version(root, dv.build_version(root, "csi-v1", CREATED))
    assert not (root / "versions").exists()


def test_validator_accepts_the_versions_folder(root):
    dv.write_version(root, dv.build_version(root, "csi-v1", CREATED))
    result = validate_path(root)
    assert result.findings == []
    assert result.passed


def test_check_finds_changed_missing_and_extra_files(root):
    dv.write_version(root, dv.build_version(root, "csi-v1", CREATED))
    assert dv.check_version(root, "csi-v1") == []
    first, second = _folders(root)
    with open(first / "trials.csv", "a", encoding="utf-8") as f:
        f.write("\n")
    (first / "notes.txt").write_text("x", encoding="utf-8")
    (second / "events.ndjson").unlink()
    problems = dv.check_version(root, "csi-v1")
    assert f"sessions/{first.name}/trials.csv: changed (SHA-256 differs)" in problems
    assert f"sessions/{first.name}/notes.txt: not in version csi-v1" in problems
    assert f"sessions/{second.name}/events.ndjson: missing" in problems
    with pytest.raises(dv.VersionError, match="does not match"):
        dv.load_version(root, "csi-v1")


def test_load_version_returns_only_the_sessions_of_the_version(root):
    dv.write_version(root, dv.build_version(root, "csi-v1", CREATED))
    make_synthetic_session(root, seed=2, start_utc=datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc))
    paths = dv.load_version(root, "csi-v1")
    assert [Path(p).name for p in paths] == [f.name for f in _folders(root)[:2]]


def test_summary_reports_counts_without_ids_dates_or_codes(root):
    m = dv.build_version(root, "csi-v1", CREATED)
    text = dv.summary_markdown(m)
    assert "| Rooms | 2 (1 residential, 1 campus) | 1, 1 |" in text
    assert "| Participants | 2 | 1, 1 |" in text
    assert "| Recording days | 2 | 1, 1 |" in text
    assert "| `fast_wave` | 3 | 1 | 432 | 1 % |" in text
    assert "| `no_gesture` | 4 | 0 | 864 | 0 % |" in text
    assert m["content_sha256"] in text
    for s in m["sessions"]:
        for private in (s["session_id"], s["folder"], s["recording_date"], s["participant_code"], s["room_id"]):
            assert private not in text
    assert "P2" not in text  # the recorder's code


def test_command_line(root, tmp_path, capsys):
    summary = tmp_path / "docs" / "csi-v1.md"
    assert dv.main([str(root), "--name", "csi-v1", "--summary", str(summary)]) == 0
    assert (root / "versions" / "csi-v1.json").is_file()
    assert summary.is_file()
    assert dv.main([str(root), "--name", "csi-v1"]) == 1          # exists
    assert dv.main([str(root), "--check", "csi-v1"]) == 0
    assert "all files unchanged" in capsys.readouterr().out
    (_folders(root)[0] / "trials.csv").write_text("changed", encoding="utf-8")
    assert dv.main([str(root), "--check", "csi-v1"]) == 1
    assert dv.main([str(root), "--check", "csi-v9"]) == 1         # no such version
    assert dv.main([str(tmp_path / "nothing"), "--name", "csi-v1"]) == 2
