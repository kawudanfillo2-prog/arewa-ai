import csv

from training.metrics import TrainingMetrics


def test_metrics_writes_header_and_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    logger = TrainingMetrics(path)
    logger.log(epoch=1, step=1, loss=0.75, learning_rate=0.0002)
    logger.log(epoch=1, step=2, loss=0.5, learning_rate=0.0002)

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert rows[0]["step"] == "1"
    assert float(rows[1]["loss"]) == 0.5


def test_metrics_appends_after_reopen(tmp_path):
    path = tmp_path / "metrics.csv"
    TrainingMetrics(path).log(epoch=1, step=1, loss=1.0, learning_rate=0.001)
    TrainingMetrics(path).log(epoch=2, step=2, loss=0.8, learning_rate=0.001)

    with path.open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 2
