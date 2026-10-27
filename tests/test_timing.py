import pytest

from skianalys.core.markers import Marker, next_gate_number, renumbered_gates
from skianalys.core.runinfo import RunInfo, guess_run_info
from skianalys.core.timing import Run, compare, split_table, timed_span, turn_summary


def gate(n, t, frame=None):
    return Marker("gate", round(t * 50) if frame is None else frame, t, gate=n)


def test_gate_numbering_follows_neighbours():
    assert next_gate_number([], 100) == 1
    markers = [gate(5, 1.0, 50), gate(6, 2.0, 100)]
    assert next_gate_number(markers, 150) == 7  # after gate 6
    assert next_gate_number(markers, 75) == 6  # after gate 5 (inserted between)
    assert next_gate_number(markers, 10) == 4  # before the first marked gate
    assert next_gate_number([gate(1, 1.0, 50)], 10) == 1  # never below 1


def test_renumbering_shifts_following_gates_only():
    g1, g2, g3 = gate(1, 1.0), gate(2, 2.0), gate(3, 3.0)
    changed = renumbered_gates([g1, g2, g3], g2, 7)
    assert [(m.id, m.gate) for m in changed] == [(g2.id, 7), (g3.id, 8)]
    assert g2.gate == 2  # copies; the originals are untouched


def test_marker_names():
    assert gate(4, 0).name == "Gate 4" and gate(4, 0).short == "4"
    assert Marker("finish", 0, 0).name == "Finish"
    assert Marker("mark", 0, 0, label="Spray").name == "Spray"
    with pytest.raises(ValueError):
        Marker("gate", 0, 0)  # gates need a number


def test_split_table():
    markers = [
        gate(5, 1.00),
        Marker("edge", 60, 1.20),
        gate(6, 2.10),
        Marker("edge", 110, 2.20),
        gate(7, 3.05),
    ]
    rows = {r.marker.name + str(r.marker.time): r for r in split_table(markers)}
    assert rows["Gate 51.0"].split is None and rows["Gate 51.0"].elapsed == 0
    assert rows["Gate 62.1"].split == pytest.approx(1.10)
    assert rows["Gate 73.05"].elapsed == pytest.approx(2.05)
    assert rows["Edge change2.2"].split == pytest.approx(1.00)  # turn time
    assert rows["Edge change1.2"].elapsed is None
    first, last = timed_span(markers)
    assert (first.gate, last.gate) == (5, 7)


def test_turn_summary():
    edges = [Marker("edge", i, t) for i, t in enumerate([0.0, 1.0, 2.1, 3.0])]
    summary = turn_summary(edges)
    assert summary.count == 3
    assert summary.mean == pytest.approx(1.0)
    assert summary.stdev == pytest.approx(0.1)
    assert turn_summary(edges[:1]).count == 0


def test_compare_runs_over_common_gates():
    # Clip A shows gates 4-7, clip B gates 5-8: compared over 5-7.
    a = Run("Hugo", [gate(4, 0.5), gate(5, 1.5), gate(6, 2.5), gate(7, 3.6)])
    b = Run("Ludvig", [gate(5, 10.0), gate(6, 11.1), gate(7, 12.0), gate(8, 13.0)])
    c = compare([a, b])
    assert [c.label(i) for i in range(len(c.keys))] == ["Gate 5", "Gate 6", "Gate 7"]
    assert c.elapsed[0] == pytest.approx((0, 1.0, 2.1))
    assert c.elapsed[1] == pytest.approx((0, 1.1, 2.0))
    assert c.section[0][1] == pytest.approx(1.0) and c.section[0][0] is None
    assert c.section_delta(1, 1) == pytest.approx(0.1)  # Ludvig lost 0.1 s to gate 6
    assert c.section_delta(0, 2) == pytest.approx(0.2)  # ... Hugo lost 0.2 s to gate 7
    assert c.elapsed_delta(0, 2) == pytest.approx(0.1)
    assert c.total_order == [1, 0]  # Ludvig fastest over 5-7


def test_compare_needs_two_common_points():
    a = Run("A", [gate(1, 0), gate(2, 1)])
    b = Run("B", [gate(2, 0), gate(3, 1)])
    assert compare([a, b]) is None
    start_finish = [Marker("start", 0, 0.0), Marker("finish", 100, 20.0)]
    assert compare([Run("A", start_finish), Run("B", start_finish)]).label(1) == "Finish"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Oslo 260908 SL Hugo A (4).MP4", ("Hugo A", "2026-09-08", "SL", "Oslo", "(4)")),
        ("Björnrike 260420 GS Ludvig.MP4", ("Ludvig", "2026-04-20", "GS", "Björnrike", "")),
        ("Elin GS Björnrike 260324 (3).MP4", ("Elin", "2026-03-24", "GS", "Björnrike", "(3)")),
        ("ErikSL241119 (2).MP4", ("Erik", "2024-11-19", "SL", "", "(2)")),
        ("HugoAGS241205 (2) (1).MP4", ("Hugo A", "2024-12-05", "GS", "", "(2) (1)")),
        ("HjalmarFolkessonGS241205 (2).MP4", ("Hjalmar Folkesson", "2024-12-05", "GS", "", "(2)")),
        ("Björnrike 260210 Hugo A åk 3.MP4", ("Hugo A", "2026-02-10", "", "Björnrike", "åk 3")),
        # Camera and phone file names name no athlete.
        ("Video.mov", ("", "", "", "", "")),
        ("IMG_1234.MOV", ("", "", "", "", "")),
        ("VID_20261027_142054.mp4", ("", "", "", "", "")),
        ("PXL_20261027_132054123.mp4", ("", "", "", "", "")),
        ("GX010123.MP4", ("", "", "", "", "")),
        ("MVI_0042.MP4", ("", "", "", "", "")),
        ("Video (2).mov", ("", "", "", "", "")),
        ("Vida SL.MP4", ("Vida", "", "SL", "", "")),  # a real name starting like one
    ],
)
def test_guess_run_info(name, expected):
    r = guess_run_info(name)
    assert (r.athlete, r.date, r.discipline, r.place, r.run) == expected


def test_session_key_and_display_name():
    a = guess_run_info("Oslo 260908 SL Hugo A (4).MP4")
    b = guess_run_info("Oslo 260908 SL Ludvig (3).MP4")
    assert a.session_key == b.session_key
    assert a.display_name() == "Hugo A (4)"
    assert RunInfo().display_name("clip") == "clip"
