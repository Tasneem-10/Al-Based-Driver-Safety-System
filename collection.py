"""One session = five rounds, 12 open and 12 closed observations per round."""
from learning import N

DELAY = 1.0
INTERVAL = 0.10


class Session:
    def __init__(self):
        self.rows = []
        self.round = 1
        self.reset_round()

    def reset_round(self):
        # Tracking loss invalidates only the unfinished round.
        self.opened = []
        self.closed = []
        self.label = 0
        self.next_sample = None

    def prompt(self, now, cue):
        cue(self.label)
        self.next_sample = now + DELAY

    def add(self, ear, now, cue):
        if self.next_sample is None:
            self.prompt(now, cue)
        if now < self.next_sample:
            return "wait"

        samples = self.closed if self.label else self.opened
        samples.append(ear)
        self.next_sample = now + INTERVAL
        if len(samples) < N:
            return "record"

        if self.label == 0:
            self.label = 1
            self.prompt(now, cue)
            return "wait"

        # A weak difference may indicate a missed instruction. Repeat this round.
        if (sum(self.opened) - sum(self.closed)) / N < 0.025:
            self.reset_round()
            cue(0)
            return "retry"

        for label, values in enumerate([self.opened, self.closed]):
            self.rows.extend((self.round, v, label) for v in values)
        if self.round == 5:
            cue(0)
            return "done"
        self.round += 1
        self.reset_round()
        self.prompt(now, cue)
        return "wait"
