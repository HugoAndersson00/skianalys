import pytest

from skianalys.ui.playback import SPEEDS, Playback


@pytest.fixture
def playback(qtbot, cfr_video):
    pb = Playback(cfr_video)
    qtbot.waitUntil(lambda: pb.shown_index == 0, timeout=3000)
    yield pb
    pb.close()


def test_speed_steps(playback):
    playback.faster()
    assert playback.speed == 2.0
    playback.faster()
    assert playback.speed == 2.0  # top of the range
    for _ in SPEEDS:
        playback.slower()
    assert playback.speed == SPEEDS[0]


def test_forward_twice_speeds_up(playback):
    playback.forward()
    assert playback.playing and playback.direction == 1 and playback.speed == 1.0
    playback.forward()
    assert playback.speed == 2.0
    playback.reverse()  # switching direction keeps the speed
    assert playback.direction == -1 and playback.speed == 2.0


def test_plays_to_end_and_stops(qtbot, playback):
    playback.set_speed(2.0)
    playback.play()
    qtbot.waitUntil(lambda: not playback.playing, timeout=5000)
    assert playback.index == playback.last


def test_reverse_from_start_begins_at_end(qtbot, playback):
    playback.set_speed(2.0)
    playback.reverse()
    assert playback.index == playback.last
    qtbot.waitUntil(lambda: not playback.playing, timeout=5000)
    assert playback.index == 0


def test_loop_wraps(qtbot, playback):
    playback.seek(10)
    playback.set_loop_in()
    playback.seek(20)
    playback.set_loop_out()
    assert playback.loop_enabled
    playback.set_speed(2.0)
    playback.play()
    assert playback.index == 10  # starting outside the loop jumps to its start
    seen = []
    playback.position_changed.connect(seen.append)
    qtbot.waitUntil(lambda: 20 in seen and seen[-1] < 15, timeout=3000)
    assert playback.playing
    assert all(10 <= i <= 20 for i in seen)
    playback.pause()


def test_loop_points_reset_when_crossed(playback):
    playback.seek(30)
    playback.set_loop_out()
    playback.seek(40)
    playback.set_loop_in()  # in after out: out is dropped
    assert (playback.loop_in, playback.loop_out, playback.loop_enabled) == (40, None, False)
    playback.toggle_loop()  # needs both points
    assert not playback.loop_enabled
    playback.clear_loop()
    assert playback.loop_in is None


def test_stepping_uses_ready_frames(qtbot, playback):
    playback.seek(30)
    qtbot.waitUntil(lambda: playback.shown_index == 30, timeout=3000)
    qtbot.waitUntil(lambda: playback.loader.request(31) is not None, timeout=3000)
    playback.step(1)
    assert playback.shown_index == 31  # shown synchronously, no round trip


def test_stale_background_frame_is_not_shown(playback):
    shown = []
    playback.frame_shown.connect(lambda i, _: shown.append(i))
    playback._seq_of[40] = playback._shown_seq - 1  # an outdated request for frame 40
    playback._on_decoded(40, object())
    assert shown == []
