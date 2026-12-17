import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from .replay_buffer import ReplayBuffer


class DDQNNet(nn.Module):

    def __init__(
            self,
            state_dim=5,
            action_dim=2
    ):

        super().__init__()

        self.net=nn.Sequential(

            nn.Linear(state_dim,64),
            nn.ReLU(),

            nn.Linear(64,32),
            nn.ReLU(),

            nn.Linear(32,action_dim)

        )


    def forward(self,x):

        return self.net(x)


class DDQNAgent:


    def __init__(
            self,
            device="cuda"
    ):

        self.device=device


        self.online=DDQNNet().to(device)

        self.target=DDQNNet().to(device)

        self.target.load_state_dict(
            self.online.state_dict()
        )


        self.optimizer=torch.optim.Adam(
            self.online.parameters(),
            lr=1e-4
        )


        self.buffer=ReplayBuffer(
            500
        )


        self.gamma=0.9

        self.batch_size=8


        # epsilon greedy
        self.epsilon=0.8

        self.epsilon_min=0.05

        self.epsilon_decay=0.9


        # 剪枝率步长0.1
        self.actions=[

            -0.05,
             0.05

        ]


    def select_action(
            self,
            state
    ):


        # exploration
        if random.random()<self.epsilon:

            action=random.randint(
                0,
                len(self.actions)-1
            )

        else:

            s=torch.tensor(
                state,
                dtype=torch.float32,
                device=self.device
            ).unsqueeze(0)


            with torch.no_grad():

                q=self.online(s)


            action=int(
                torch.argmax(q)
            )


        return action


    def decay_epsilon(self):

        self.epsilon=max(

            self.epsilon_min,

            self.epsilon*self.epsilon_decay

        )


    def push(
            self,
            *args
    ):

        self.buffer.push(
            *args
        )


    def update(self):


        if len(self.buffer)<self.batch_size:

            return


        batch=self.buffer.sample(
            self.batch_size
        )


        states,actions,rewards,next_states,dones=zip(*batch)


        states=torch.tensor(
            states,
            dtype=torch.float32,
            device=self.device
        )


        next_states=torch.tensor(
            next_states,
            dtype=torch.float32,
            device=self.device
        )


        actions=torch.tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )


        rewards=torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )


        dones=torch.tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )


        q=self.online(states)


        q=q.gather(
            1,
            actions.unsqueeze(1)
        ).squeeze(1)


        with torch.no_grad():


            next_action=torch.argmax(

                self.online(next_states),

                dim=1

            )


            next_q=self.target(next_states)


            next_q=next_q.gather(

                1,

                next_action.unsqueeze(1)

            ).squeeze(1)


            target=rewards + (

                self.gamma*
                next_q*
                (1-dones)

            )


        loss=F.mse_loss(
            q,
            target
        )


        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()


    def update_target(self):

        self.target.load_state_dict(
            self.online.state_dict()
        )