import time


class Timer:
    def __init__(self):
        self.reset()

    def reset(self):
        self._start = time.time()

    def elapsed(self) -> float:
        return time.time() - self._start
