import argparse
import numpy as np
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam
import torch
import random
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import os
import warnings
import ansys.fluent.core as pyfluent
import time
import subprocess
from scipy.interpolate import griddata
import math
from scipy.stats import ks_2samp
import shutil

warnings.filterwarnings('ignore')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

timenow = 0


def fanin_init(size, fanin=None):
    """weight initializer known from https://arxiv.org/abs/1502.01852"""
    fanin = fanin or size[0]
    v = 1.0 / np.sqrt(fanin)
    return torch.Tensor(size).uniform_(-v, v).to(device)


def get_state(solver, refine_scale=1):
    """返回当前状态的温度、速度平方、反应速率，大小为105*18与缩放倍数的乘积"""
    """returen temperature, velocity_squared, reaction_rate, each of shape (105*refine_scale, 18*refine_scale)"""
    field_data = solver.fields.solution_variable_data
    sv_t = field_data.get_data(solution_variable_name="SV_T", zone_names=["geo2.5x---"], domain_name="phase-1")
    sv_centroid = field_data.get_data(solution_variable_name="SV_CENTROID", zone_names=["geo2.5x---"],
                                      domain_name="phase-1")
    sv_reac0 = field_data.get_data(solution_variable_name="SV_DPMS_REACTION_RATE_POST_0", zone_names=["geo2.5x---"],
                                   domain_name="phase-1")
    sv_reac1 = field_data.get_data(solution_variable_name="SV_DPMS_REACTION_RATE_POST_1", zone_names=["geo2.5x---"],
                                   domain_name="phase-1")
    sv_u = field_data.get_data(solution_variable_name="SV_U", zone_names=["geo2.5x---"], domain_name="phase-1")
    sv_v = field_data.get_data(solution_variable_name="SV_V", zone_names=["geo2.5x---"], domain_name="phase-1")
    sv_w = field_data.get_data(solution_variable_name="SV_W", zone_names=["geo2.5x---"], domain_name="phase-1")
    position = sv_centroid['geo2.5x---'].reshape(-1, 3)
    temperature = sv_t['geo2.5x---'].reshape(-1, 1)
    reaction0 = sv_reac0['geo2.5x---'].reshape(-1, 1)
    reaction1 = sv_reac1['geo2.5x---'].reshape(-1, 1)
    u = sv_u['geo2.5x---'].reshape(-1, 1)
    v = sv_v['geo2.5x---'].reshape(-1, 1)
    w = sv_w['geo2.5x---'].reshape(-1, 1)
    array_position = position[:, 1:3]
    array_temperature = temperature[:, 0]
    array_reaction0 = reaction0[:, 0]
    array_reaction1 = reaction1[:, 0]
    velocity = u * u + v * v + w * w
    array_velocity = velocity[:, 0]
    # RL_AMR网格为105*18规格(y*z)
    # RL_AMR mesh is of size 105*18 (y*z)
    rows = 105 * refine_scale
    cols = 18 * refine_scale
    grid_y, grid_z = np.mgrid[0:0.42:(rows + 2) * 1j, -0.035:0.035:(cols + 2) * 1j]
    grid_temperature = griddata(array_position, array_temperature, (grid_y, grid_z), method='linear')
    grid_reaction0 = griddata(array_position, array_reaction0, (grid_y, grid_z), method='linear')
    grid_reaction1 = griddata(array_position, array_reaction1, (grid_y, grid_z), method='linear')
    grid_velocity = griddata(array_position, array_velocity, (grid_y, grid_z), method='linear')
    grid_temperature = grid_temperature[1:-1, 1:-1]
    grid_reaction0 = grid_reaction0[1:-1, 1:-1]
    grid_reaction1 = grid_reaction1[1:-1, 1:-1]
    grid_velocity = grid_velocity[1:-1, 1:-1]
    grid_reaction = grid_reaction0 + grid_reaction1
    return grid_temperature, grid_velocity, grid_reaction


def calculate_particle_reward(file1, file2, sample_size_ratio=0.1, seed=42):
    """计算颗粒奖励"""
    """calculate particle reward"""

    def load_particle_data(file_path):
        return np.loadtxt(file_path, delimiter='\t', skiprows=1)

    def calculate_kinetic_energy(velocities):
        return 0.5 * np.sum(velocities ** 2, axis=1)

    def sample_data(matrix, sample_size, seed=42):
        np.random.seed(seed)
        indices = np.random.choice(matrix.shape[0], size=sample_size, replace=False)
        return matrix[indices]

    data1 = load_particle_data(file1)
    data2 = load_particle_data(file2)
    data1_sample = sample_data(data1, int(sample_size_ratio * len(data1)), seed)
    data2_sample = sample_data(data2, int(sample_size_ratio * len(data2)), seed)
    velocities1 = data1_sample[:, 4:7]
    velocities2 = data2_sample[:, 4:7]
    temperature1 = data1_sample[:, 8]
    temperature2 = data2_sample[:, 8]
    kinetic_energy1 = calculate_kinetic_energy(velocities1)
    kinetic_energy2 = calculate_kinetic_energy(velocities2)
    D1, _ = ks_2samp(kinetic_energy1, kinetic_energy2)
    D2, _ = ks_2samp(temperature1, temperature2)
    similarity = 1 - (D1 + D2)
    if timenow < 5:
        reward = math.atanh(similarity * 0.999) * 10
    else:
        reward = math.atanh(similarity * 0.999) * 15 - 20
    return reward


def calculate_gas_reward(a_csv, b_csv, error_limit):
    """计算气体奖励"""
    """calculate gas reward"""
    a_data = np.loadtxt(a_csv, delimiter=' ', usecols=1, skiprows=4)
    b_data = np.loadtxt(b_csv, delimiter=' ', usecols=1, skiprows=4)

    x = len(b_data)
    sum_a = np.cumsum(a_data[:x])
    sum_b = np.cumsum(b_data[:x])
    sum_tot = abs(np.sum(a_data))

    absolute_error = np.abs(sum_a - sum_b)
    if x <= 1150:
        return 0
    else:
        mean_absolute_error = np.mean(absolute_error[-50:])
    similarity_score = 40 * (1 - mean_absolute_error / (sum_tot * error_limit))
    reward = max(-40, min(40, similarity_score))
    return reward


def calculate_cell_reward(x):
    if x <= 80000:
        return np.interp(x, [2000, 80000], [10, -20])
    else:
        return np.interp(x, [80000, 120000], [-20, -600])


def delete_specific_lines(input_file, lines_to_delete):
    with open(input_file, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    with open(input_file, 'w', encoding='utf-8') as file:
        for index, line in enumerate(lines):
            if index + 1 not in lines_to_delete:
                file.write(line)


class CNNActor(nn.Module):
    def __init__(self):
        super(CNNActor, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 13 * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc_out_bool = nn.Linear(128, 4)
        self.fc_out_continuous = nn.Linear(128, 4)
        self.to(device)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        bool_output = torch.sigmoid(self.fc_out_bool(x))  # 输出4个布尔值 output four boolean values
        continuous_output = torch.tanh(self.fc_out_continuous(x))  # 输出4个连续变量 output four continuous variables
        action = torch.cat((bool_output, continuous_output), dim=1)  # 将两个输出拼接在一起，形成最终输出 concatenate the two outputs to form the final output
        return action


class CNNCritic(nn.Module):
    def __init__(self):
        super(CNNCritic, self).__init__()
        # 卷积层处理状态输入
        # Convolutional layers to process the state input
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 13 * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.to(device)

        self.fc_action1 = nn.Linear(8, 128)  # 4 boolean + 4 continuous = 8

        self.fc_combined = nn.Linear(128 + 128, 256)
        self.fc_out = nn.Linear(256, 1)  # Output Q-value

    def forward(self, state, action):

        x = F.relu(self.conv1(state))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        # Process action
        action = action.squeeze(1)
        action = F.relu(self.fc_action1(action))

        # Combine state and action
        combined = torch.cat((x, action), dim=1)
        x = F.relu(self.fc_combined(combined))
        q_value = self.fc_out(x)

        return q_value


class ReplayBuffer(object):
    def __init__(self, buffer_size, random_seed=123):
        self.buffer_size = buffer_size
        self.count = 0
        self.buffer = []
        random.seed(random_seed)

    def add(self, s, a, r, t, s2):
        experience = (s, a, r, t, s2)
        if self.count < self.buffer_size:
            self.buffer.append(experience)
            self.count += 1
        else:
            self.buffer.pop(0)
            self.buffer.append(experience)

    def size(self):
        return self.count

    def sample_batch(self, batch_size):
        if self.count < batch_size:
            batch = random.sample(self.buffer, self.count)
        else:
            batch = random.sample(self.buffer, batch_size)

        s_batch = torch.stack([_[0] for _ in batch]).to(device)
        a_batch = torch.tensor([_[1] for _ in batch], dtype=torch.float32).to(device)
        r_batch = torch.tensor([_[2] for _ in batch], dtype=torch.float32).to(device)
        t_batch = torch.tensor([_[3] for _ in batch], dtype=torch.float32).to(device)
        s2_batch = torch.stack([_[4] for _ in batch]).to(device)
        print('sample_batch done')
        return s_batch, a_batch, r_batch, t_batch, s2_batch


class OUNoise:
    def __init__(self, action_dimension=8, mu=0, theta=0.15, sigma=0.1):
        self.action_dimension = action_dimension
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dimension) * self.mu
        self.reset()

    def reset(self):
        self.state = np.ones(self.action_dimension) * self.mu

    def noise(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(self.action_dimension)
        self.state = x + dx
        return self.state


class DDPG:
    def __init__(self, gamma: float):
        self.policy = CNNActor().to(device)
        self.value = CNNCritic().to(device)
        self.target_policy = CNNActor().to(device)
        self.target_value = CNNCritic().to(device)
        self.target_policy.load_state_dict(self.policy.state_dict())
        self.target_value.load_state_dict(self.value.state_dict())
        self.gamma = gamma

    def get_action(self, state):
        state = state.to(device)
        action = self.policy(state)

        return action

    def compute_policy_loss(self, bs, ba, br, bd, bns):
        predicted_action = self.get_action(bs)
        loss = -self.value(bs, predicted_action).mean()
        return loss

    def compute_value_loss(self, bs, ba, br, bd, bns):
        with torch.no_grad():
            predicted_bna = self.target_policy(bns)
            target_value = self.gamma * self.target_value(bns, predicted_bna).squeeze() * (1 - bd) + br
        value = self.value(bs, ba).squeeze()
        loss = F.mse_loss(value, target_value)
        return loss

    def soft_update(self, tau=0.01):
        for target_param, param in zip(self.target_value.parameters(), self.value.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
        for target_param, param in zip(self.target_policy.parameters(), self.policy.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)


def apply_action(solver, action):
    action_limit = random.random()
    """应用动作"""
    """apply action"""
    if action[0, 0] > action_limit:
        solver.setup.named_expressions['flag_heter'] = {"definition": "True"}
    else:
        solver.setup.named_expressions['flag_heter'] = {"definition": "False"}
    if action[0, 1] > action_limit:
        solver.setup.named_expressions['flag_homo'] = {"definition": "True"}
    else:
        solver.setup.named_expressions['flag_homo'] = {"definition": "False"}
    if action[0, 2] > action_limit:
        solver.setup.named_expressions['flag_temperature'] = {"definition": "True"}
    else:
        solver.setup.named_expressions['flag_temperature'] = {"definition": "False"}
    if action[0, 3] > action_limit:
        solver.setup.named_expressions['flag_velocity'] = {"definition": "True"}
    else:
        solver.setup.named_expressions['flag_velocity'] = {"definition": "False"}
    solver.tui.solve.cell_registers.edit('tem_refine', 'type', 'field-value', 'option',
                                         'more-than-std-dev ' + str(action[0, 4]))
    solver.tui.solve.cell_registers.edit('tem_coarsen', 'type', 'field-value', 'option',
                                         'less-than-std-dev ' + str(action[0, 4]))
    solver.tui.solve.cell_registers.edit('velo_refine', 'type', 'field-value', 'option',
                                         'more-than-std-dev ' + str(action[0, 5]))
    solver.tui.solve.cell_registers.edit('velo_coarsen', 'type', 'field-value', 'option',
                                         'less-than-std-dev ' + str(action[0, 5]))
    solver.tui.solve.cell_registers.edit('reac_refine', 'type', 'field-value', 'option',
                                         'more-than-std-dev ' + str(action[0, 6]))
    solver.tui.solve.cell_registers.edit('reac_coarsen', 'type', 'field-value', 'option',
                                         'less-than-std-dev ' + str(action[0, 6]))
    solver.tui.solve.cell_registers.edit('reac_refine1', 'type', 'field-value', 'option',
                                         'more-than-std-dev ' + str(action[0, 7]))
    solver.tui.solve.cell_registers.edit('reac_coarsen1', 'type', 'field-value', 'option',
                                         'less-than-std-dev ' + str(action[0, 7]))


def preprocess_tensor(tensor):
    assert tensor.size() == (3, 105, 18), "Input tensor must be of shape [3, 105, 18]"
    temperature = tensor[0]  # 温度场 temperature field
    velocity = tensor[1]  # 速度场 velocity field
    reaction_rate = tensor[2]  # 反应速率场 reaction rate field

    #归一化并防止除以零 normalize and prevent division by zero

    def normalize(channel):
        min_val, max_val = channel.min(), channel.max()
        if max_val - min_val > 1e-4:  # 防止除以零 prevent division by zero
            return (channel - min_val) / (max_val - min_val)
        else:
            return torch.zeros_like(channel)

    temperature = normalize(temperature)
    velocity = normalize(velocity)
    reaction_rate = normalize(reaction_rate)
    preprocessed_tensor = torch.stack([temperature, velocity, reaction_rate])

    return preprocessed_tensor


def train(args, agent: DDPG):
    solver = pyfluent.launch_fluent(
        precision="double",
        dimension=3,
        processor_count=14,
        ui_mode="hidden_gui",
        mode="solver")
    policy_optimizer = Adam(agent.policy.parameters(), lr=args.lr_policy)
    value_optimizer = Adam(agent.value.parameters(), lr=args.lr_value)
    replay_buffer = ReplayBuffer(buffer_size=args.buffer_size)
    max_episode_reward = -float("inf")

    # 是否继续训练
    # Resume training or not
    if args.resume_training:
        state_dict = torch.load(os.path.join(args.output_dir, "model.bin"))
        agent.policy.load_state_dict(state_dict["policy"])
        agent.value.load_state_dict(state_dict["value"])
        policy_optimizer.load_state_dict(state_dict["policy_optimizer"])
        value_optimizer.load_state_dict(state_dict["value_optimizer"])
        if not args.clear_buffer:
            replay_buffer.buffer = torch.load(os.path.join(args.output_dir, "replay_buffer.bin"))
            replay_buffer.count = len(replay_buffer.buffer)
        max_episode_reward = state_dict["max_episode_reward"]
        args.warm_steps = 0
    log = defaultdict(list)
    episode_reward = 0
    episode_length = 0

    value_loss_list = [0]
    policy_loss_list = [0]
    # 重置环境
    # reset environment
    solver.file.read(file_type="case", file_name='RL-AMR.cas.h5')
    try:
        os.remove('ch4-flowrate-rfile.out')
        os.remove('h2-flowrate-rfile.out')
        os.remove('co-flowrate-rfile.out')
        os.remove('co2-flowrate-rfile.out')
        os.remove('cell-count-rfile.out')
    except FileNotFoundError:
        pass
    for filename in os.listdir():
        if filename.endswith(".dpmrpt"):
            file_path = os.path.join(filename)
            os.remove(file_path)
    os.system("taskkill /f /im edem.exe")

    run_edem = subprocess.Popen('edem.exe --console -i \"J:/RL-AMR/input.dem\" -R -p 14 -r 3 -E 2 --cs', shell=True)

    time.sleep(30)
    solver.tui.solve.initialize.compute_defaults.mass_flow_inlet('inlet')
    solver.tui.solve.initialize.initialize_flow()
    solver.tui.define.edem_coupling.connect('no')
    default_action = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    default_action = np.expand_dims(default_action, axis=0)
    apply_action(solver, default_action)

    tem, velo, reac = get_state(solver, refine_scale=1)
    tem_tensor = torch.tensor(tem, dtype=torch.float32)
    velo_tensor = torch.tensor(velo, dtype=torch.float32)
    reac_tensor = torch.tensor(reac, dtype=torch.float32)
    input_tensor = torch.stack([tem_tensor, velo_tensor, reac_tensor], dim=0)
    state = preprocess_tensor(input_tensor)

    check_steps = 10
    time_step = 0.001
    max_iteration = 45
    particle_file = 'particle.dpmrpt'
    title = 'ParticleResidenceTime	ParticleXPosition	ParticleYPosition	ParticleZPosition	ParticleXVelocity	ParticleYVelocity	   ParticleZVelocity	ParticleDiameter	ParticleTemperature	ParticleDensity	ParticleMass	ParticleNumberinParcel'
    solver.tui.solve.set.transient_controls.time_step_size(time_step)
    timenow = 0
    weight_accuracy = 1.4
    ou_noise = OUNoise(action_dimension=8, theta=0.15, sigma=0.2)
    for i in range(args.max_steps):
        done = False
        # 获取动作
        single_state = state.unsqueeze(0)
        noise = ou_noise.noise()
        if i % 150 == 0:
            ou_noise.reset()
        action = agent.get_action(single_state.to(device))
        action = action.detach().cpu().numpy()
        action = (action + noise).clip(-1, 1)
        print("action->", action)
        apply_action(solver, action)
        # 执行动作
        # Execute action
        solver.tui.solve.dual_time_iterate(check_steps, max_iteration)
        timenow = timenow + 1
        solver.file.read_journal(file_name_list=['export_particle.jou'])

        delete_specific_lines(particle_file, range(1, 21))
        with open(particle_file, 'r+', encoding='utf-8') as file:
            content = file.read()
            file.seek(0, 0)
            file.write(title + '\n' + content)
        os.rename(particle_file, f'particle_{timenow}.dpmrpt')
        # 获取下一步状态
        # Get next state
        tem, velo, reac = get_state(solver, refine_scale=1)
        tem_tensor = torch.tensor(tem, dtype=torch.float32)
        velo_tensor = torch.tensor(velo, dtype=torch.float32)
        reac_tensor = torch.tensor(reac, dtype=torch.float32)
        next_state = torch.stack([tem_tensor, velo_tensor, reac_tensor], dim=0)
        next_state = preprocess_tensor(next_state)
        # 获取奖励
        # Get reward
        groundtruth_particle = 'ground_truth/particle_' + str(timenow) + '.dpmrpt'
        test_particle = 'particle_' + str(timenow) + '.dpmrpt'
        groundtruth_h2 = 'ground_truth/h2-flowrate-rfile.out'
        test_h2 = 'h2-flowrate-rfile.out'
        groundtruth_ch4 = 'ground_truth/ch4-flowrate-rfile.out'
        test_ch4 = 'ch4-flowrate-rfile.out'
        cell_count = np.loadtxt('cell-count-rfile.out', delimiter=' ', usecols=1, skiprows=4)
        cell_count_now = cell_count[-1]
        cell_count_reward = calculate_cell_reward(cell_count_now)
        particle_reward = calculate_particle_reward(groundtruth_particle, test_particle)
        h2_reward = calculate_gas_reward(groundtruth_h2, test_h2, 0.02)
        ch4_reward = calculate_gas_reward(groundtruth_ch4, test_ch4, 0.04)
        gas_reward = 0.6 * h2_reward + 0.4 * ch4_reward
        reward = weight_accuracy * (particle_reward + gas_reward) + (2 - weight_accuracy) * cell_count_reward
        if ((i > args.warm_steps) or args.resume_training) and (timenow % 10 == 0):
            for _ in range(20):
                bs, ba, br, bd, bns = replay_buffer.sample_batch(args.batch_size)
                value_loss = agent.compute_value_loss(bs, ba, br, bd, bns)
                value_optimizer.zero_grad()
                value_loss.backward()
                value_optimizer.step()
                value_loss_list.append(value_loss.item())
                policy_loss = agent.compute_policy_loss(bs, ba, br, bd, bns)
                policy_optimizer.zero_grad()
                policy_loss.backward()
                policy_optimizer.step()
                policy_loss_list.append(policy_loss.item())
                agent.soft_update()
            log_file = open(os.path.join(args.output_dir, "training_log.txt"), "a")
            log_file.write(f"steps={i}, time={timenow * 0.01:.3f},episode reward={episode_reward:.2f}, max episode reward={max_episode_reward:.2f}, value loss={np.mean(value_loss_list):.2f}, policy loss={np.mean(policy_loss_list):.2f}" + "\r\n")
            log_file.close()
        # 判断是否结束
        # Determine if done
        if (timenow == 300) or (episode_reward < -200):
            done = True
            timenow = 0
        replay_buffer.add(state, action, reward, done, next_state)
        state = next_state
        episode_reward += reward
        episode_length += 1

        if done:
            torch.save(replay_buffer.buffer, os.path.join(args.output_dir, "replay_buffer.bin"))
            if episode_reward > max_episode_reward:
                max_episode_reward = episode_reward
                torch.save({"policy": agent.policy.state_dict(),
                            "value": agent.value.state_dict(),
                            "policy_optimizer": policy_optimizer.state_dict(),
                            "value_optimizer": value_optimizer.state_dict(),
                            "max_episode_reward": max_episode_reward
                            }, os.path.join(args.output_dir, "model.bin"))
            print(f"i={i}, episode reward={episode_reward:.2f}, max episode reward={max_episode_reward:.2f}, value loss={np.mean(value_loss_list):.2f}, policy loss={np.mean(policy_loss_list):.2f}")
            log["episode_reward"].append(episode_reward)
            # 重置环境
            # reset environment
            solver.exit()
            time.sleep(10)
            solver = pyfluent.launch_fluent(
                precision="double",
                dimension=3,
                processor_count=14,
                ui_mode="hidden_gui",
                mode="solver")
            solver.file.read(file_type="case", file_name='RL-AMR.cas.h5')
            current_path = os.getcwd()
            new_folder = os.path.join(current_path, str(i))
            os.makedirs(new_folder, exist_ok=True)
            files_to_move = ['ch4-flowrate-rfile.out', 'h2-flowrate-rfile.out', 'co-flowrate-rfile.out',
                             'co2-flowrate-rfile.out', 'cell-count-rfile.out']
            dpmrpt_files = [f for f in os.listdir(current_path) if f.endswith('.dpmrpt')]
            for file_name in files_to_move + dpmrpt_files:
                src_path = os.path.join(current_path, file_name)
                if os.path.exists(src_path):
                    shutil.move(src_path, new_folder)
            os.system("taskkill /f /im edem.exe")
            run_edem = subprocess.Popen('edem.exe --console -i \"J:/RL-AMR/input.dem\" -R -p 14 -r 3 -E 2 --cs',
                                        shell=True)

            time.sleep(30)
            solver.tui.solve.initialize.compute_defaults.mass_flow_inlet('inlet')
            solver.tui.solve.initialize.initialize_flow()
            solver.tui.define.edem_coupling.connect('no')
            tem, velo, reac = get_state(solver, refine_scale=1)
            tem_tensor = torch.tensor(tem, dtype=torch.float32)
            velo_tensor = torch.tensor(velo, dtype=torch.float32)
            reac_tensor = torch.tensor(reac, dtype=torch.float32)
            input_tensor = torch.stack([tem_tensor, velo_tensor, reac_tensor], dim=0)
            state = preprocess_tensor(input_tensor)

            episode_reward = 0
            episode_length = 0
            value_loss_list = [0]
            policy_loss_list = [0]

            if i > args.warm_steps:
                for _ in range(20):
                    bs, ba, br, bd, bns = replay_buffer.sample_batch(args.batch_size)
                    value_loss = agent.compute_value_loss(bs, ba, br, bd, bns)
                    value_optimizer.zero_grad()
                    value_loss.backward()
                    value_optimizer.step()
                    value_loss_list.append(value_loss.item())
                    policy_loss = agent.compute_policy_loss(bs, ba, br, bd, bns)
                    policy_optimizer.zero_grad()
                    policy_loss.backward()
                    policy_optimizer.step()
                    policy_loss_list.append(policy_loss.item())
                    agent.soft_update()
    moving_avg = []
    d = deque(maxlen=10)
    for x in log["episode_reward"]:
        d.append(x)
        moving_avg.append(np.mean(d))
    plt.plot(moving_avg)
    plt.xlabel("episode")
    plt.ylabel("episode reward")
    plt.savefig(f"{args.output_dir}/episode_reward.png", bbox_inches="tight")


def eval(args, agent: DDPG):
    solver = pyfluent.launch_fluent(
        precision="double",
        dimension=3,
        processor_count=14,
        ui_mode="hidden_gui",
        mode="solver")
    done = False
    state_dict = torch.load(os.path.join(args.output_dir, "model.bin"))
    agent.policy.load_state_dict(state_dict["policy"])
    agent.value.load_state_dict(state_dict["value"])
    episode_reward = 0
    # 重置环境
    # reset environment
    solver.file.read(file_type="case", file_name='RL-AMR.cas.h5')
    try:
        os.remove('ch4-flowrate-rfile.out')
        os.remove('h2-flowrate-rfile.out')
        os.remove('co-flowrate-rfile.out')
        os.remove('co2-flowrate-rfile.out')
        os.remove('cell-count-rfile.out')
    except FileNotFoundError:
        pass
    for filename in os.listdir():
        if filename.endswith(".dpmrpt"):
            file_path = os.path.join(filename)
            os.remove(file_path)
    os.system("taskkill /f /im edem.exe")
    run_edem = subprocess.Popen('edem.exe --console -i \"J:/RL-AMR/input.dem\" -R -p 14 -r 3 -E 2 --cs', shell=True)

    time.sleep(30)
    solver.tui.solve.initialize.compute_defaults.mass_flow_inlet('inlet')
    solver.tui.solve.initialize.initialize_flow()
    solver.tui.define.edem_coupling.connect('no')
    default_action = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    default_action = np.expand_dims(default_action, axis=0)
    apply_action(solver, default_action)
    tem, velo, reac = get_state(solver, refine_scale=1)
    tem_tensor = torch.tensor(tem, dtype=torch.float32)
    velo_tensor = torch.tensor(velo, dtype=torch.float32)
    reac_tensor = torch.tensor(reac, dtype=torch.float32)
    input_tensor = torch.stack([tem_tensor, velo_tensor, reac_tensor], dim=0)
    state = preprocess_tensor(input_tensor)
    check_steps = 10
    time_step = 0.001
    max_iteration = 45
    particle_file = 'particle.dpmrpt'
    title = 'ParticleResidenceTime	ParticleXPosition	ParticleYPosition	ParticleZPosition	ParticleXVelocity	ParticleYVelocity	   ParticleZVelocity	ParticleDiameter	ParticleTemperature	ParticleDensity	ParticleMass	ParticleNumberinParcel'
    solver.tui.solve.set.transient_controls.time_step_size(time_step)
    timenow = 0
    eval_steps = 300
    weight_accuracy = 1.2
    for i in range(eval_steps):
        single_state = state.unsqueeze(0)
        action = agent.get_action(single_state.to(device))
        action = action.detach().cpu().numpy()
        apply_action(solver, action)
        # 执行动作
        # Execute action
        solver.tui.solve.dual_time_iterate(check_steps, max_iteration)
        timenow = timenow + 1
        solver.file.read_journal(file_name_list=['export_particle.jou'])
        delete_specific_lines(particle_file, range(1, 21))
        with open(particle_file, 'r+', encoding='utf-8') as file:
            content = file.read()
            file.seek(0, 0)
            file.write(title + '\n' + content)
        os.rename(particle_file, f'particle_{timenow}.dpmrpt')
        # 获取下一步状态
        # Get next state
        tem, velo, reac = get_state(solver, refine_scale=1)
        tem_tensor = torch.tensor(tem, dtype=torch.float32)
        velo_tensor = torch.tensor(velo, dtype=torch.float32)
        reac_tensor = torch.tensor(reac, dtype=torch.float32)
        next_state = torch.stack([tem_tensor, velo_tensor, reac_tensor], dim=0)
        next_state = preprocess_tensor(next_state)
        # 获取奖励
        # Get reward
        groundtruth_particle = 'ground_truth/particle_' + str(timenow) + '.dpmrpt'
        test_particle = 'particle_' + str(timenow) + '.dpmrpt'
        groundtruth_h2 = 'ground_truth/h2-flowrate-rfile.out'
        test_h2 = 'h2-flowrate-rfile.out'
        groundtruth_ch4 = 'ground_truth/ch4-flowrate-rfile.out'
        test_ch4 = 'ch4-flowrate-rfile.out'
        cell_count = np.loadtxt('cell-count-rfile.out', delimiter=' ', usecols=1, skiprows=4)
        cell_count_now = cell_count[-1]
        cell_count_reward = calculate_cell_reward(cell_count_now)
        particle_reward = calculate_particle_reward(groundtruth_particle, test_particle)
        h2_reward = calculate_gas_reward(groundtruth_h2, test_h2, 0.02)
        ch4_reward = calculate_gas_reward(groundtruth_ch4, test_ch4, 0.03)
        gas_reward = 0.5 * h2_reward + 0.5 * ch4_reward
        reward = weight_accuracy * (particle_reward + gas_reward) + (2 - weight_accuracy) * cell_count_reward
        episode_reward += reward
        # 判断是否结束
        # Determine if done
        if timenow == 300:
            done = True
            timenow = 0
        if done:
            print(f"episode reward={episode_reward}")
            os.system("taskkill /f /im edem.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", default=30000, type=int)
    parser.add_argument("--warm_steps", default=300, type=int)
    parser.add_argument("--gamma", default=0.95, type=float, help="discount")
    parser.add_argument("--batch_size", default=256, type=int)
    parser.add_argument("--lr_policy", default=5e-4, type=float)
    parser.add_argument("--lr_value", default=1e-3, type=float)
    parser.add_argument("--tau", default=0.003, type=float, help="target network update coefficient")
    parser.add_argument("--buffer_size", default=1500, type=int, help="replay buff size")
    parser.add_argument("--output_dir", default="output", type=str, help="result output dir")
    parser.add_argument("--model_path", type=str, help="if test mode, import the model")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--resume_training", action="store_true")
    parser.add_argument("--clear_buffer", action="store_false")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    agent = DDPG(args.gamma)
    args.do_train = True
    args.do_eval = False
    args.resume_training = True
    args.clear_buffer = True
    if args.do_train:
        train(args, agent)
    if args.do_eval:
        eval(args, agent)