import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lcslot.trainer import train_toy_model


def test_train_toy_model_runs_optimizer_steps_and_reports_metrics():
    report = train_toy_model(steps=2, seed=23)

    assert report.steps == 2
    assert report.initial_loss > 0.0
    assert report.final_loss > 0.0
    assert report.parameter_delta > 0.0
    assert "answer" in report.loss_terms
    assert "contrastive" in report.loss_terms
