from session import SessionState, SessionStateMachine


def test_wake_and_follow_up_flow():
    now = [0.0]
    session = SessionStateMachine(clock=lambda: now[0])
    session.wake()
    assert session.state == SessionState.ACTIVE

    now[0] = 1.0
    session.command_received()
    session.response_finished(follow_up=True)
    assert session.state == SessionState.FOLLOW_UP
    assert not session.expired()

    now[0] = 9.1
    assert session.expired()


def test_standby_timeout():
    now = [0.0]
    session = SessionStateMachine(clock=lambda: now[0], active_s=6.0)
    session.wake()
    now[0] = 6.0
    assert session.expired()
    session.standby()
    assert session.state == SessionState.STANDBY


def test_follow_up_is_not_an_alias_of_active():
    assert SessionState.FOLLOW_UP is not SessionState.ACTIVE


def test_restart_follow_up_moves_deadline():
    now = [0.0]
    s = SessionStateMachine(clock=lambda: now[0])
    s.wake(); s.command_received(); s.response_finished(follow_up=True)
    now[0] = 5.0
    s.restart_follow_up()
    now[0] = 12.0
    assert not s.expired()
    now[0] = 13.1
    assert s.expired()