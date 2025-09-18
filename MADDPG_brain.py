import torch
import torch.nn.functional as F
import numpy as np



def onehot_from_logits(logits, eps=0.01):
    ''' 生成最优动作的独热（one-hot）形式 '''
    argmax_acs = (logits == logits.max(1, keepdim=True)[0]).float()
    # 生成随机动作,转换成独热形式
    rand_acs = torch.autograd.Variable(torch.eye(logits.shape[1])[[
        np.random.choice(range(logits.shape[1]), size=logits.shape[0])
    ]],
                                       requires_grad=False).to(logits.device)
    # 通过epsilon-贪婪算法来选择用哪个动作
    return torch.stack([
        argmax_acs[i] if r > eps else rand_acs[i]
        for i, r in enumerate(torch.rand(logits.shape[0]))
    ])


def sample_gumbel(shape, eps=1e-20, tens_type=torch.FloatTensor):
    """从Gumbel(0,1)分布中采样"""
    U = torch.autograd.Variable(tens_type(*shape).uniform_(),
                                requires_grad=False)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_softmax_sample(logits, temperature):
    """ 从Gumbel-Softmax分布中采样"""
    y = logits + sample_gumbel(logits.shape, tens_type=type(logits.data)).to(
        logits.device)
    return F.softmax(y / temperature, dim=1)


def gumbel_softmax(logits, temperature=1.0):
    """从Gumbel-Softmax分布中采样,并进行离散化"""
    y = gumbel_softmax_sample(logits, temperature)
    y_hard = onehot_from_logits(y)
    y = (y_hard.to(logits.device) - y).detach() + y
    # 返回一个y_hard的独热量,但是它的梯度是y,我们既能够得到一个与环境交互的离散动作,又可以
    # 正确地反传梯度
    return y


class TwoLayerFC(torch.nn.Module):
    def __init__(self, num_in, num_out, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(num_in, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, num_out)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# 定义DDPG类 后续MADDPG会重复调用这个类 为每个智能体生成相应的A-C网络
class DDPG:  # critic_input_dim 拼接了所有agents的观测和动作
    ''' DDPG算法 '''
    def __init__(self, state_dim, action_dim, critic_input_dim, hidden_dim, actor_lr, critic_lr, device):
        self.actor = TwoLayerFC(state_dim, action_dim, hidden_dim).to(device)  # 策略网络输入agent的观测state_dim 输出动作action_dim
        self.target_actor = TwoLayerFC(state_dim, action_dim, hidden_dim).to(device)  # 目标策略网络输入agent的观测state_dim 输出动作action_dim
        self.critic = TwoLayerFC(critic_input_dim, 1, hidden_dim).to(device)  # 价值网络输入所有agents的观测和动作critic_input_dim 输出Q值 1维度
        self.target_critic = TwoLayerFC(critic_input_dim, 1, hidden_dim).to(device)  # 目标价值网络输入所有agents的观测和动作critic_input_dim 输出Q值 1维度
        self.target_actor.load_state_dict(self.actor.state_dict())  # 初始化目标策略网络和价值网络拥有相同的参数
        self.target_critic.load_state_dict(self.critic.state_dict())  # 初始化目标价值网络和价值网络拥有相同的参数
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)  # 设置优化器和学习率
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)  # 设置优化器和学习率

    def take_action(self, state, explore=False):
        action = self.actor(state)
        if explore:
            action = gumbel_softmax(action)
        else:
            action = onehot_from_logits(action)
        return action.detach().cpu().numpy()[0]

    def soft_update(self, net, target_net, tau):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - tau) + param.data * tau)


class MADDPG:
    def __init__(self, env, device, actor_lr, critic_lr, hidden_dim, state_dims, action_dims, critic_input_dim, gamma, tau):
        self.agents = []  # 为每个agent创建一个DDPG实例 存储至空列表self.agents = []中
        for i in range(len(env.agents)):
            self.agents.append(DDPG(state_dims[i], action_dims[i], critic_input_dim, hidden_dim, actor_lr, critic_lr, device))
        self.gamma = gamma  # 折扣因子
        self.tau = tau  # 软更新参数
        self.critic_criterion = torch.nn.MSELoss()
        self.device = device

    # 两个注解类：方便获取当前策略列表和目标策略列表 通过策略生成相应的动作（用于拼接动作、计算target actions等）
    @property
    def policies(self):
        return [agt.actor for agt in self.agents]

    @property
    def target_policies(self):
        return [agt.target_actor for agt in self.agents]

    def take_action(self, states, explore):
        states = [
            torch.tensor([states[i]], dtype=torch.float, device=self.device)
            for i in range(len(self.agents))
        ]
        return [
            agent.take_action(state, explore)
            for agent, state in zip(self.agents, states)
        ]

    def update(self, sample, i_agent):  # 更新第i个agent的网络参数
        obs, act, rew, next_obs, done = sample  # 拿到经验回放区的样本数据
        cur_agent = self.agents[i_agent]  # 拿到第i个agent的DDPG实例 进行update

        """更新价值网络"""
        cur_agent.critic_optimizer.zero_grad()
        # 对每个agent，用目标策略网络pi对next_obs生成动作后 也就是：for循环 会逐一抽取策略列表self.target_policies中的每一个pi 以及相应的观测状态_next_obs
        # 然后用pi(_next_obs)生成目标策略网络的动作 并最终将所有的动作保存在all_target_act[]列表中
        all_target_act = [
            onehot_from_logits(pi(_next_obs))
            for pi, _next_obs in zip(self.target_policies, next_obs)
        ]
        # 把所有agent的next_obs和对应的target action拼接成集中式训练下价值网络的输入向量，维度应为(batch_size, critic_input_dim)
        target_critic_input = torch.cat((*next_obs, *all_target_act), dim=1)  # 将next_obs与all_target_act[]中的目标网络动作进行拼接
        # 集中式训练下计算第i个agent的的TD目标 这里需要用到所有agent的观测和动作，即：target_critic_input
        target_critic_value = rew[i_agent].view(-1, 1) + self.gamma * cur_agent.target_critic(target_critic_input) * (1 - done[i_agent].view(-1, 1))
        critic_input = torch.cat((*obs, *act), dim=1)  # 当前批次的(obs, act)拼接 obs和act是存储的经验观测和动作
        critic_value = cur_agent.critic(critic_input)  # critic对当前样本数据(s,a)的预测（形状 (batch,1)） Q值
        critic_loss = self.critic_criterion(critic_value, target_critic_value.detach())  # 均方误差损失函数 更新价值网络的参数 梯度下降
        critic_loss.backward()
        cur_agent.critic_optimizer.step()

        """更新策略网络"""
        cur_agent.actor_optimizer.zero_grad()
        cur_actor_out = cur_agent.actor(obs[i_agent])  # 得到当前agent对其observation输出的logits（动作）
        cur_act_vf_in = gumbel_softmax(cur_actor_out)  # 使用Gumbel-Softmax得到可微的近似one-hot，用于把actor的输出“插回”到critic的输入里，从而能通过critic的Q值对actor参数求梯度。
        all_actor_acs = []
        for i, (pi, _obs) in enumerate(zip(self.policies, obs)):
            if i == i_agent:
                all_actor_acs.append(cur_act_vf_in)
            else:
                #  对于其它agent，使用onehot_from_logits(pi(_obs))（即把其他agent的策略视为固定的deterministic one-hot），
                #  这样在计算actor的梯度时，只有当前agent的action是可微的（因为用了gumbel-softmax）；其他agent的动作被视为常数。
                all_actor_acs.append(onehot_from_logits(pi(_obs)))
        # 拼接所有obs和动作（其中本agent的动作来自gumbel-softmax，其余来自one-hot），输入critic，得到cur_agent.critic(vf_in)，取负号与mean作为actor的loss
        vf_in = torch.cat((*obs, *all_actor_acs), dim=1)
        # 策略网络的目标：最大化Q值，这里取负号后通过梯度下降实现梯度上升
        # 因为我们希望 最大化Q值（也就是让actor选择的动作尽可能好），所以在优化时取负号，变成最小化-Q值。
        actor_loss = -cur_agent.critic(vf_in).mean()  # PyTorch 的 optimizer.step() 默认是做梯度下降，所以这里写 -critic.mean() 等价于梯度上升
        # 加小正则项（防止logits过大）
        actor_loss += (cur_actor_out**2).mean() * 1e-3  # 对actor输出logits加一个小的L2正则，防止logits过大导致数值不稳定或softmax饱和
        actor_loss.backward()
        cur_agent.actor_optimizer.step()

    def update_all_targets(self):
        for agt in self.agents:
            agt.soft_update(agt.actor, agt.target_actor, self.tau)
            agt.soft_update(agt.critic, agt.target_critic, self.tau)