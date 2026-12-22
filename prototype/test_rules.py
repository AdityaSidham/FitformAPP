from rules import calculate_angle, step_curl, step_press, step_squat


def count(step, angles):
    stage, reps = None, 0
    for a in angles:
        stage, reps = step(stage, reps, a)
    return reps


def test_angle():
    assert round(calculate_angle((0, 1), (0, 0), (1, 0))) == 90
    assert round(calculate_angle((-1, 0), (0, 0), (1, 0))) == 180
    assert round(calculate_angle((1, 0), (0, 0), (1, 0.0001))) == 0


def test_full_curl_counts_and_half_curl_does_not():
    assert count(step_curl, [170, 90, 25, 90, 170, 90, 25]) == 2
    assert count(step_curl, [170, 90, 60, 90, 170]) == 0


def test_press():
    assert count(step_press, [95, 140, 172, 140, 95, 140, 172]) == 2
    assert count(step_press, [95, 140, 160, 95]) == 0


def test_shallow_squat_no_longer_counts():
    assert count(step_squat, [172, 129, 172]) == 0
    assert count(step_squat, [172, 129, 95, 129, 172]) == 1


def test_squat_counts_on_the_way_up_once():
    assert count(step_squat, [172, 130, 95]) == 0
    assert count(step_squat, [172, 95, 104, 95, 172, 171]) == 1


def test_starting_at_the_bottom_needs_a_stand_up():
    assert count(step_squat, [90, 120, 172]) == 1
