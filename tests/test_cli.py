import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from typer.testing import CliRunner

from lcslot.cli import app


runner = CliRunner()


def test_cli_inspect_config_prints_optimizer_and_trainer_sections():
    result = runner.invoke(app, ["inspect-config", "trainer.steps=4", "optimizer.name=lion"])

    assert result.exit_code == 0
    assert "optimizer:" in result.stdout
    assert "name: lion" in result.stdout
    assert "steps: 4" in result.stdout


def test_cli_train_smoke_runs_one_step():
    result = runner.invoke(app, ["train", "--steps", "1", "--output-dir", "runs/test-cli"])

    assert result.exit_code == 0
    assert "steps=1" in result.stdout
    assert "checkpoint=" in result.stdout


def test_cli_resume_inherits_optimizer_from_checkpoint_config_when_not_explicit():
    first = runner.invoke(app, ["train", "--optimizer", "lion", "--steps", "1", "--output-dir", "runs/test-cli-resume"])
    assert first.exit_code == 0

    resumed = runner.invoke(
        app,
        [
            "train",
            "--steps",
            "2",
            "--output-dir",
            "runs/test-cli-resume",
            "--resume-from",
            "runs/test-cli-resume/checkpoint.pt",
        ],
    )

    assert resumed.exit_code == 0
    assert "steps=2" in resumed.stdout


def test_cli_reader_smoke_runs_with_fake_reader():
    result = runner.invoke(app, ["reader-smoke", "--fake-reader", "--question", "A or B?"])

    assert result.exit_code == 0
    assert "model=fake-reader" in result.stdout
    assert "answer=A" in result.stdout


def test_cli_longbench_eval_runs_fixture_with_fake_reader():
    fixture = Path("tests/fixtures/longbench_min.jsonl")

    result = runner.invoke(
        app,
        [
            "longbench-eval",
            "--fixture",
            str(fixture),
            "--fake-reader",
            "--fake-answer-needle",
            "hidden answer is B=B",
            "--limit",
            "1",
            "--include-full-context",
        ],
    )

    assert result.exit_code == 0
    assert "examples=1" in result.stdout
    assert "question_only_accuracy=0.0000" in result.stdout
    assert "lcslot_accuracy=1.0000" in result.stdout
    assert "official_longbench_v2_qwen35_4b=50.0000" in result.stdout


def test_cli_longbench_eval_forwards_quantization_to_hf_reader(monkeypatch):
    fixture = Path("tests/fixtures/longbench_min.jsonl")
    captured: dict[str, str | int | None] = {}

    class StubHFReader:
        def __init__(self, *, model_id: str, max_new_tokens: int, quantization: str | None):
            captured["model_id"] = model_id
            captured["max_new_tokens"] = max_new_tokens
            captured["quantization"] = quantization

        def generate(self, request):
            from lcslot.reader import ReaderResponse

            return ReaderResponse(text="A", prompt=request.question, model_id=str(captured["model_id"]))

    monkeypatch.setattr("lcslot.cli.HFLocalReader", StubHFReader)

    result = runner.invoke(
        app,
        [
            "longbench-eval",
            "--fixture",
            str(fixture),
            "--model-id",
            "Qwen/Qwen3.5-4B",
            "--quantization",
            "4bit",
            "--limit",
            "1",
        ],
    )

    assert result.exit_code == 0
    assert captured == {
        "model_id": "Qwen/Qwen3.5-4B",
        "max_new_tokens": 32,
        "quantization": "4bit",
    }
