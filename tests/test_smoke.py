import mm.run


def test_entry_point_exists():
    assert callable(mm.run.main)
