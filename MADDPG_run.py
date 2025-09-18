# 该脚本用MADDPG在MPE（multiagent-particle-envs）的simple_adversary环境上训练多智能体
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
import os
sys.path.append(r"S:\software\PythonWorkspace_RL_GYM\Reinforcement-Learning-main\Model\DRL_Learning\MARL\multiagent-particle-envs")
import rl_utils
from MADDPG_brain import MADDPG
from multiagent.environment import MultiAgentEnv
import multiagent.scenarios as scenarios


def make_env(scenario_name):
    # 从环境文件脚本中创建环境
    # scenario = scenarios.load(scenario_name + ".py").Scenario()
    scenario_path = os.path.join(os.path.dirname(scenarios.__file__), scenario_name + ".py")
    scenario = scenarios.load(scenario_path).Scenario()
    world = scenario.make_world()
    env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation)
    return env


num_episodes = 5000  # 总训练回合
episode_length = 25  # 每条序列的最大长度，即：每回合最多的步数
buffer_size = 100000  # replay buffer的容量
hidden_dim = 64  # 网络隐藏层维度
actor_lr = 1e-2  # 策略网络学习率
critic_lr = 1e-2  # 价值网络学习率
gamma = 0.95  # 折扣因子
tau = 1e-2  #  软更新参数
batch_size = 1024  # 采样批大小
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
update_interval = 100  # 延迟更新策略 间隔步长
minimal_size = 4000  # 至少收集4000条样本才开始训练

env_id = "simple_adversary"
env = make_env(env_id)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)

state_dims = []  # 存储agents观测的列表
action_dims = []  # 存储agents动作的列表
for action_space in env.action_space:
    action_dims.append(action_space.n)
for state_space in env.observation_space:
    state_dims.append(state_space.shape[0])
critic_input_dim = sum(state_dims) + sum(action_dims)  # agents观测和动作的维度之和

maddpg = MADDPG(env, device, actor_lr, critic_lr, hidden_dim, state_dims, action_dims, critic_input_dim, gamma, tau)



def evaluate(env_id, maddpg, n_episode=10, episode_length=25):
    # 对学习的策略进行评估,此时不会进行探索
    env = make_env(env_id)
    returns = np.zeros(len(env.agents))
    for _ in range(n_episode):
        obs = env.reset()
        for t_i in range(episode_length):
            actions = maddpg.take_action(obs, explore=False)
            obs, rew, done, info = env.step(actions)
            rew = np.array(rew)
            returns += rew / n_episode
    return returns.tolist()


return_list = []  # 初始化奖列表 用于记录每一轮的回报（return）
total_step = 0  # 初始化步数计数器
for i_episode in range(num_episodes):
    state = env.reset()
    # ep_returns = np.zeros(len(env.agents))
    for e_i in range(episode_length):
        actions = maddpg.take_action(state, explore=True)
        next_state, reward, done, _ = env.step(actions)
        replay_buffer.add(state, actions, reward, next_state, done)
        state = next_state

        total_step += 1
        if replay_buffer.size() >= minimal_size and total_step % update_interval == 0:
            sample = replay_buffer.sample(batch_size)

            def stack_array(x):
                rearranged = [[sub_x[i] for sub_x in x]
                              for i in range(len(x[0]))]
                return [
                    torch.FloatTensor(np.vstack(aa)).to(device)
                    for aa in rearranged
                ]

            sample = [stack_array(x) for x in sample]
            for a_i in range(len(env.agents)):
                maddpg.update(sample, a_i)
            maddpg.update_all_targets()  # 软更新网络参数
    if (i_episode + 1) % 100 == 0:
        ep_returns = evaluate(env_id, maddpg, n_episode=100)
        return_list.append(ep_returns)
        print(f"Episode: {i_episode+1}, {ep_returns}")


return_array = np.array(return_list)  # shape: (num_points, num_agents)

agent_names = ["adversary_0", "agent_0", "agent_1"]

# 画每个 agent 的曲线
for i, agent_name in enumerate(agent_names):
    plt.figure()
    # x 轴: 对应 episode
    x = np.arange(return_array.shape[0]) * 100  # 每 100 episode 采样一次
    # y 轴: 奖励做滑动平均
    y = rl_utils.moving_average(return_array[:, i], 9)
    plt.plot(x, y)
    plt.xlabel("Episodes")
    plt.ylabel("Returns")
    plt.title(f"{agent_name} by MADDPG")
    plt.grid(True)
    plt.show()
