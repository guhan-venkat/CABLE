"""Before two of the tests were scored, the checksums of their files were written into LOCK files. The files here still fit them."""
import hashlib
import re
from pathlib import Path

import pytest

LOCKS = sorted((Path(__file__).resolve().parents[1] / "study").glob("*/LOCK*.txt"))


@pytest.mark.parametrize("lock", LOCKS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_lock(lock):
    files = re.findall(r"^([0-9a-f]{64})  (\S+)$", lock.read_text(), re.M)      # lines on whole folders of recordings are not files of this copy
    assert files
    for want, name in files:
        assert hashlib.sha256((lock.parent / name).read_bytes()).hexdigest() == want, name


def test_number_of_locks():
    assert len(LOCKS) == 5
