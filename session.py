from enum import Enum


class SessionState(Enum):
    STANDBY = "standby"
    ACTIVE = "active"
    THINKING = "thinking"
    SPEAKING = "speaking"
    FOLLOW_UP = "follow_up"



class SessionStateMachine:
    def __init__(self, clock=None, active_s=6.0, follow_up_s=8.0):
        self.clock = clock or __import__("time").monotonic
        self.active_s = active_s
        self.follow_up_s = follow_up_s
        self.state = SessionState.STANDBY
        self.deadline = None

    def wake(self):
        if self.state == SessionState.STANDBY:
            self.state = SessionState.ACTIVE
            self.deadline = self.clock() + self.active_s

    def command_received(self):
        if self.state in (SessionState.ACTIVE, SessionState.FOLLOW_UP):
            self.state = SessionState.THINKING
            self.deadline = None

    def response_started(self):
        self.state = SessionState.SPEAKING
        self.deadline = None

    def response_finished(self, follow_up=True):
        if follow_up:
            self.state = SessionState.FOLLOW_UP
            self.deadline = self.clock() + self.follow_up_s
        else:
            self.standby()

    def restart_follow_up(self):
        """Call after the reply has finished speaking: the window starts now."""
        if self.state == SessionState.FOLLOW_UP:
            self.deadline = self.clock() + self.follow_up_s

    def standby(self):
        self.state = SessionState.STANDBY
        self.deadline = None

    def expired(self):
        return self.deadline is not None and self.clock() >= self.deadline
