import random
import numpy as np


class ReplayBuffer:


    def __init__(
            self,
            capacity=200
    ):

        self.capacity=capacity

        self.buffer=[]


    def push(
            self,
            state,
            action,
            reward,
            next_state,
            done
    ):

        item=(

            np.array(
                state,
                dtype=np.float32
            ),

            int(action),

            float(reward),

            np.array(
                next_state,
                dtype=np.float32
            ),

            bool(done)

        )


        if len(self.buffer)>=self.capacity:

            self.buffer.pop(0)


        self.buffer.append(item)


    def sample(
            self,
            batch_size
    ):

        return random.sample(
            self.buffer,
            batch_size
        )


    def __len__(self):

        return len(self.buffer)