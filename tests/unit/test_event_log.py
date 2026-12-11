import json
import logging

import pytest

from api.main import setup_event_log


@pytest.fixture
def event_logger():
    logger = logging.getLogger("cropguardian.events")
    saved, level = logger.handlers[:], logger.level
    logger.handlers = []
    yield logger
    for handler in logger.handlers:
        handler.close()
    logger.handlers = saved
    logger.setLevel(level)


def test_events_are_written_one_per_line(event_logger, tmp_path):
    path = tmp_path / "logs" / "events.jsonl"
    setup_event_log(path)
    setup_event_log(path)  # a second start must not duplicate lines
    event_logger.info(json.dumps({"event": "advisory"}))
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"event": "advisory"}]


def test_unwritable_location_does_not_stop_startup(event_logger, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    setup_event_log(blocker / "events.jsonl")
    assert event_logger.handlers == []
