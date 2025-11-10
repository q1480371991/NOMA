
"""Vehicular Network Environments."""
import time
import dm_env
from dm_env import specs# 用于定义环境中的观测、动作等空间规格
from acme.types import NestedSpec# Acme框架中用于嵌套规格的类型
import numpy as np
from typing import List, Tuple, NamedTuple, Optional
import Environment.environmentConfig as env_config# 导入环境配置模块
from Environment.dataStruct import timeSlots, taskList, edgeList, vehicleList
from Environment.utilities import compute_channel_gain, generate_complex_normal_distribution, compute_transmission_rate, compute_SINR, cover_mW_to_W
np.set_printoptions(threshold=np.inf)
from Log.logger import myapp
# 定义了 vehicularNetworkEnvConfig 数据类（基于 dataclasses），集中存储环境的所有配置参数。
# 模拟车联网环境的动态变化（如车辆移动、任务生成、资源分配），为强化学习智能体提供交互接口（状态观测、动作反馈、奖励计算）。
class vehicularNetworkEnv(dm_env.Environment):
    """Vehicular Network Environment built on the dm_env framework."""
    
    def __init__(
        self, 
        envConfig: Optional[env_config.vehicularNetworkEnvConfig] = None,
        time_slots: Optional[timeSlots] = None,
        task_list: Optional[taskList] = None,
        vehicle_list: Optional[vehicleList] = None,
        edge_list: Optional[edgeList] = None,
        distance_matrix: Optional[np.ndarray] = None, 
        channel_condition_matrix: Optional[np.ndarray] = None, 
        vehicle_index_within_edges: Optional[List[List[List[int]]]] = None,
        vehicle_observed_index_within_edges: Optional[List[List[List[int]]]] = None,
        flatten_space: Optional[bool] = False,
        occuiped: Optional[bool] = False,
        for_mad5pg: Optional[bool] = True,
    ) -> None:
        """初始化车联网环境
               参数说明：
                   envConfig: 环境配置对象，包含所有环境参数
                   time_slots: 时间槽对象，管理时间步信息
                   task_list: 任务列表对象，包含所有任务信息
                   vehicle_list: 车辆列表对象，包含所有车辆信息
                   edge_list: 边缘节点列表对象，包含所有边缘节点信息
                   distance_matrix: 距离矩阵，存储车辆与边缘节点的距离
                   channel_condition_matrix: 信道条件矩阵，存储信道质量信息
                   vehicle_index_within_edges: 每个边缘节点覆盖的车辆索引列表
                   vehicle_observed_index_within_edges: 每个边缘节点可观测到的车辆索引列表
                   flatten_space: 是否将观测/动作空间展平
                   occuiped: 是否考虑资源占用
                   for_mad5pg: 是否为MAD5PG算法设计的环境
        """
        # 初始化环境配置，如果未提供则使用默认配置
        if envConfig is None:
            self._config = env_config.vehicularNetworkEnvConfig()
            # 生成车辆种子列表（用于随机数生成）
            self._config.vehicle_seeds += [i for i in range(self._config.vehicle_number)]
            # 计算每个边缘节点的车辆数量（总车辆数/边缘节点数）
            self._config.vehicle_number_within_edges = int(self._config.vehicle_number / self._config.edge_number)
            # 定义动作空间、观测空间、奖励空间等的大小
            self._config.action_size, self._config.observation_size, self._config.reward_size, \
                self._config.critic_network_action_size = define_size_of_spaces(self._config.vehicle_number_within_edges, self._config.edge_number, self._config.task_assigned_number)
        else:
            self._config = envConfig
        # 初始化距离矩阵和信道条件矩阵，如果未提供则自动生成
        if distance_matrix is None:
            self._distance_matrix, self._channel_condition_matrix, self._vehicle_index_within_edges, self._vehicle_observed_index_within_edges = init_distance_matrix_and_radio_coverage_matrix(
                env_config=self._config,
                vehicle_list=vehicle_list,
                edge_list=edge_list,
            )
        else:
            # 使用外部提供的矩阵
            self._distance_matrix = distance_matrix
            self._channel_condition_matrix = channel_condition_matrix
            self._vehicle_index_within_edges = vehicle_index_within_edges
            self._vehicle_observed_index_within_edges = vehicle_observed_index_within_edges
        # 初始化时间槽，如果未提供则使用配置参数生成
        if time_slots is None:
            self._time_slots: timeSlots = timeSlots(
                start=self._config.time_slot_start,
                end=self._config.time_slot_end,
                slot_length=self._config.time_slot_length,
            )
        else:
            self._time_slots = time_slots
        # 初始化任务列表，如果未提供则使用配置参数生成
        if task_list is None:
            self._task_list: taskList = taskList(
                tasks_number=self._config.task_number,
                minimum_data_size=self._config.task_minimum_data_size,
                maximum_data_size=self._config.task_maximum_data_size,
                minimum_computation_cycles=self._config.task_minimum_computation_cycles,
                maximum_computation_cycles=self._config.task_maximum_computation_cycles,
                minimum_delay_thresholds=self._config.task_minimum_delay_thresholds,
                maximum_delay_thresholds=self._config.task_maximum_delay_thresholds,
                seed=self._config.task_seed,
            )
        else:
            self._task_list = task_list
        # 初始化车辆列表，如果未提供则使用配置参数生成
        if vehicle_list is None:
            self._vehicle_list: vehicleList = vehicleList(
                vehicle_number=self._config.vehicle_number,
                time_slots=self._time_slots,
                trajectories_file_name=self._config.trajectories_file_name,
                slot_number=self._config.time_slot_number,
                task_number=self._config.task_number,
                task_request_rate=self._config.task_request_rate,
                seeds=self._config.vehicle_seeds,
            )
        else:
            self._vehicle_list = vehicle_list
        # 初始化边缘节点列表，如果未提供则使用配置参数生成
        if edge_list is None:
            self._edge_list: edgeList = edgeList(
                edge_number=self._config.edge_number,
                power=self._config.edge_power,
                bandwidth=self._config.edge_bandwidth,
                minimum_computing_cycles=self._config.edge_minimum_computing_cycles,
                maximum_computing_cycles=self._config.edge_maximum_computing_cycles,
                communication_range=self._config.communication_range,
                # 边缘节点的坐标列表（3x3网格分布）
                edge_xs=[500, 1500, 2500, 500, 1500, 2500, 500, 1500, 2500],
                edge_ys=[2500, 2500, 2500, 1500, 1500, 1500, 500, 500, 500],
                seed=self._config.edge_seed,
            )
        else:
            self._edge_list = edge_list
        # 初始化奖励数组
        self._reward: np.ndarray = np.zeros(self._config.reward_size)
        # 初始化资源占用矩阵：记录每个边缘节点在每个时间槽的功率和计算资源占用
        self._occupied_power = np.zeros(shape=(self._config.edge_number, self._config.time_slot_number))
        self._occupied_computing_resources = np.zeros(shape=(self._config.edge_number, self._config.time_slot_number))
        # 环境状态标志：是否需要重置
        self._reset_next_step: bool = True
        # 空间展平标志
        self._flatten_space: bool = flatten_space
        # 资源占用标志
        self._occuiped: bool = occuiped
        # MAD5PG算法适配标志
        self._for_mad5pg: bool = for_mad5pg
        
    def reset(self) -> dm_env.TimeStep:
        """重置环境状态并返回初始观测
                返回：
                    初始时间步（TimeStep）对象，包含初始观测
        """
        # 重置时间槽
        self._time_slots.reset()
        # 重置资源占用矩阵
        self._occupied_power = np.zeros(shape=(self._config.edge_number, self._config.time_slot_number))
        self._occupied_computing_resources = np.zeros(shape=(self._config.edge_number, self._config.time_slot_number))
        # 更新状态标志：不需要重置
        self._reset_next_step = False
        # 返回初始观测（restart类型的TimeStep）
        return dm_env.restart(observation=self._observation())

    def step(self, action: np.ndarray):
        """执行一步环境动态，根据智能体动作更新环境状态

                参数：
                    action: 智能体选择的动作

                返回：
                    时间步（TimeStep）对象，包含新的观测、奖励等
                    以及一系列性能指标（累积奖励、SINR、延迟等）
        """
        # 如果需要重置，则先执行重置
        if self._reset_next_step:
            return self.reset()
        # 计算奖励和相关性能指标（使用凸优化方法）
        self._reward, cumulative_reward, average_vehicle_SINR, average_vehicle_intar_interference, average_vehicle_inter_interference, \
            average_vehicle_interference, average_transmision_time, average_wired_transmission_time, average_execution_time, average_service_time, successful_serviced_number, task_offloaded_number, task_required_number = self.compute_reward_with_convex_optimization(action)
        # 生成新的观测
        observation = self._observation()
        # 检查是否到达 episode 结束条件（时间槽结束）
        if self._time_slots.is_end():
            self._reset_next_step = True
            # 返回终止类型的TimeStep和性能指标
            return dm_env.termination(observation=observation, reward=self._reward), cumulative_reward, average_vehicle_SINR, average_vehicle_intar_interference, average_vehicle_inter_interference, \
            average_vehicle_interference, average_transmision_time, average_wired_transmission_time, average_execution_time, average_service_time, successful_serviced_number, task_offloaded_number, task_required_number
        # 推进时间槽 时隙+1
        self._time_slots.add_time()
        # 返回过渡类型的TimeStep和性能指标
        return dm_env.transition(observation=observation, reward=self._reward), cumulative_reward, average_vehicle_SINR, average_vehicle_intar_interference, average_vehicle_inter_interference, \
            average_vehicle_interference, average_transmision_time, average_wired_transmission_time, average_execution_time, average_service_time, successful_serviced_number, task_offloaded_number, task_required_number
    
    def get_transmission_power_with_convex_optimization(self):
        """使用凸优化方法计算车辆的传输功率
                核心逻辑：通过两次功率分配（初始均分+基于SINR的优化分配）实现资源的高效利用
                功能：
                    根据边缘节点的功率限制和车辆分布，为每个车辆分配传输功率
                    计算信干噪比（SINR）和干扰信息
        """
        # 初始化SINR矩阵（车辆数 x （边缘节点数+1））
        vehicle_SINR = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 初始化干扰矩阵（内部干扰和外部干扰）
        vehicle_intar_edge_inference = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        vehicle_inter_edge_inference = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 初始化车辆-边缘节点传输功率矩阵
        vehicle_edge_transmission_power = np.zeros((self._config.vehicle_number, self._config.edge_number))
        #  第一阶段：基于边缘节点内车辆数量均分功率（初始分配）  遍历每个边缘节点
        for edge_index in range(self._config.edge_number):
            # 获取当前时间槽下该边缘节点覆盖的车辆索引
            vehicle_index_within_edge = self._vehicle_index_within_edges[edge_index][self._time_slots.now()]
            # 计算该时隙该边缘节点下的任务数量（即覆盖的车辆数）
            tasks_number_within_edge = len(vehicle_index_within_edge)
            # 获取当前边缘节点对象
            the_edge = self._edge_list.get_edge_by_index(edge_index)
            # 获取边缘节点的总功率和已占用功率
            edge_power = the_edge.get_power()
            edge_occupied_power = self._occupied_power[edge_index][self._time_slots.now()]
            # 遍历该边缘节点下的每个车辆
            for i in range(int(tasks_number_within_edge)):
                vehicle_index = vehicle_index_within_edge[i]
                # 如果考虑资源占用
                if self._occuiped:
                    # 如果剩余功率不足，传输功率设为0
                    if edge_power - edge_occupied_power <= 0:
                        vehicle_edge_transmission_power[vehicle_index][edge_index] = 0
                    else:# 剩余功率按车辆数均分
                        vehicle_edge_transmission_power[vehicle_index][edge_index] = 1 / tasks_number_within_edge * (edge_power - edge_occupied_power)
                else:# 不考虑占用时，总功率按车辆数均分
                    vehicle_edge_transmission_power[vehicle_index][edge_index] = 1 /tasks_number_within_edge * edge_power
                        
        
        """计算干扰（基于初始功率分配）"""
        for edge_index in range(self._config.edge_number):
            # 当前边缘节点覆盖的车辆
            vehicle_index_within_edge = self._vehicle_index_within_edges[edge_index][self._time_slots.now()]
            # 初始化其他边缘节点对当前边缘节点的干扰
            edge_inter_interference = np.zeros((self._config.edge_number))
            # 计算边缘节点间的干扰（inter-edge interference）
            for other_edge_index in range(self._config.edge_number):
                if other_edge_index != edge_index: # 排除自身
                    # 其他边缘节点覆盖的车辆
                    vehicle_index_within_other_edge = self._vehicle_index_within_edges[other_edge_index][self._time_slots.now()]
                    for other_vehicle_index in vehicle_index_within_other_edge:
                        # 其他车辆到当前边缘节点的信道条件
                        other_channel_condition = self._channel_condition_matrix[other_vehicle_index][edge_index][self._time_slots.now()]
                        # 计算干扰：信道条件平方 * 传输功率（单位转换为瓦特）
                        inter_interference = np.power(np.absolute(other_channel_condition), 2) * cover_mW_to_W(vehicle_edge_transmission_power[other_vehicle_index][other_edge_index])
                        edge_inter_interference[other_edge_index] += inter_interference
            # 计算边缘节点内的干扰（intra-edge interference）
            if vehicle_index_within_edge != []: # 若当前边缘节点有车辆
                for vehicle_index in vehicle_index_within_edge:
                    # 当前车辆到边缘节点的信道条件
                    channel_condition = self._channel_condition_matrix[vehicle_index][edge_index][self._time_slots.now()]
                    # 遍历同边缘节点内的其他车辆
                    for other_vehicle_index in vehicle_index_within_edge:
                        if other_vehicle_index != vehicle_index:# 排除自身
                            other_channel_condition = self._channel_condition_matrix[other_vehicle_index][edge_index][self._time_slots.now()]
                            # 仅当其他车辆信道条件更差时计入干扰（避免重复计算）
                            if other_channel_condition < channel_condition:
                                vehicle_intar_edge_inference[vehicle_index, -1] += np.power(np.absolute(other_channel_condition), 2) * cover_mW_to_W(vehicle_edge_transmission_power[other_vehicle_index][edge_index])
                            
        """计算SINR（基于初始功率和干扰）"""
        for edge_index in range(self._config.edge_number):
            if self._vehicle_index_within_edges[edge_index][self._time_slots.now()] != []:  # 若有车辆
                for vehicle_index in self._vehicle_index_within_edges[edge_index][self._time_slots.now()]:
                    # 调用工具函数计算SINR   为什么是-1  不应该是vehicle_SINR[vehicle_index, edge_index]吗，v到e的SINR
                    vehicle_SINR[vehicle_index, -1] = compute_SINR(
                        white_gaussian_noise=self._config.white_gaussian_noise, # 高斯白噪声
                        channel_condition=self._channel_condition_matrix[vehicle_index][edge_index][self._time_slots.now()],# 信道条件
                        transmission_power=vehicle_edge_transmission_power[vehicle_index][edge_index],# 传输功率
                        intra_edge_interference=vehicle_intar_edge_inference[vehicle_index][-1],# 内部干扰
                        inter_edge_interference=vehicle_inter_edge_inference[vehicle_index][-1],)# 外部干扰
        
        """Updata the transmission power"""
        """第二阶段：基于SINR优化传输功率（凸优化核心）"""
        # 重置功率矩阵，准备重新分配
        vehicle_edge_transmission_power = np.zeros((self._config.vehicle_number, self._config.edge_number))

        for edge_index in range(self._config.edge_number):
            #当前时隙 当前边缘节点e下的车辆
            vehicle_index_within_edge = self._vehicle_index_within_edges[edge_index][self._time_slots.now()]
            #当前边缘节点e下的任务数量  即车辆数量（一辆车只有一个任务）
            tasks_number_within_edge = len(vehicle_index_within_edge)
            #当前边缘节点e
            the_edge = self._edge_list.get_edge_by_index(edge_index)
            
            edge_power = the_edge.get_power()
            edge_occupied_power = self._occupied_power[edge_index][self._time_slots.now()]
            # 计算归一化因子：所有车辆的SINR/(1+SINR)之和
            divided_sum = 0
            for i in range(int(tasks_number_within_edge)):#遍历所有车辆
                vehicle_index = vehicle_index_within_edge[i]
                # 为什么是 - 1  不应该是vehicle_SINR[vehicle_index, edge_index]吗，v到e的SINR
                divided_sum = divided_sum + ( vehicle_SINR[vehicle_index, -1] / (1 + vehicle_SINR[vehicle_index, -1]))
            # 基于SINR比例分配功率（凸优化策略）
            for i in range(int(tasks_number_within_edge)):
                vehicle_index = vehicle_index_within_edge[i]
                if self._occuiped:# 考虑已占用的功率
                    if edge_power - edge_occupied_power <= 0:
                        # 剩余功率为0，分配0功率
                        vehicle_edge_transmission_power[vehicle_index][edge_index] = 0
                    else:
                        # 按SINR/(1+SINR)比例分配剩余功率
                        vehicle_edge_transmission_power[vehicle_index][edge_index] = vehicle_SINR[vehicle_index, -1] / (1 + vehicle_SINR[vehicle_index, -1]) / divided_sum * (edge_power - edge_occupied_power)
                else:# 按SINR/(1+SINR)比例分配总功率
                    # 功率比例（power_ratio）：每辆车的SINR / (1 + SINR)除以总和divided_sum，得到该车辆应占的功率比例（范围[0, 1]）。
                    # 归一化保证公平性：通过总和divided_sum归一化，确保所有车辆的功率之和不超过边缘节点的可用功率（总功率或剩余功率）。
                    vehicle_edge_transmission_power[vehicle_index][edge_index] = vehicle_SINR[vehicle_index, -1] / (1 + vehicle_SINR[vehicle_index, -1]) / divided_sum * edge_power
            # 注释部分为初始均分策略，用于对比
            # for i in range(int(tasks_number_within_edge)):
            #     vehicle_index = vehicle_index_within_edge[i]
            #     if self._occuiped:
            #         if edge_power - edge_occupied_power <= 0:
            #             vehicle_edge_transmission_power[vehicle_index][edge_index] = 0
            #         else:
            #             vehicle_edge_transmission_power[vehicle_index][edge_index] = 1 / tasks_number_within_edge * (edge_power - edge_occupied_power)
            #     else:
            #         vehicle_edge_transmission_power[vehicle_index][edge_index] = 1 / tasks_number_within_edge * edge_power

        # print("vehicle_edge_transmission_power: ", vehicle_edge_transmission_power)
        # 返回优化后的传输功率矩阵
        return vehicle_edge_transmission_power
    
        
    def compute_reward_with_convex_optimization(
        self,
        action: np.ndarray,
    ):
        """
                基于凸优化策略计算奖励和相关性能指标
                核心逻辑：通过凸优化方法分配传输功率和计算资源，评估任务处理的成功率、延迟等指标，最终生成奖励值
                流程：解析动作→分配传输功率→任务卸载决策→计算资源占用→评估服务质量→生成奖励
                Args:
                    action: 智能体选择的动作（包含任务卸载决策、资源分配比例等）

                Returns:
                    rewards: 每个边缘节点的奖励值
                    cumulative_reward: 全局累积奖励（任务成功率）
                    average_vehicle_SINR: 车辆平均信噪比
                    average_vehicle_intar_interference: 边缘节点内平均干扰
                    average_vehicle_inter_interference: 边缘节点间平均干扰
                    average_vehicle_interference: 总平均干扰
                    average_transmision_time: 平均无线传输时间
                    average_wired_transmission_time: 平均边缘节点间有线传输时间
                    average_execution_time: 平均任务执行时间
                    average_service_time: 平均任务总服务时间（传输+执行）
                    successful_serviced_number: 成功完成的任务数
                    task_offloaded_number: 卸载的任务总数
                    task_required_number: 生成的任务总数
        """
        actions = np.array(action)
        
        punished_time = 30# 惩罚时间阈值（超过该时间视为任务失败）
        if self._flatten_space:
            # 如果需要展平动作空间，将动作重塑为（边缘节点数，每个边缘节点的动作维度）
            actions = np.reshape(np.array(actions), newshape=(self._config.edge_number, self._config.action_size))
        # 初始化存储各类指标的数组  +1是额外包含本地处理（Local Processing） 的情况
        # 车辆与边缘节点（含本地处理）的SINR矩阵：[车辆数, 边缘节点数+1]，+1用于本地处理场景
        vehicle_SINR = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆与边缘节点的传输时间矩阵
        vehicle_transmission_time = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆与边缘节点的执行时间矩阵
        vehicle_execution_time = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆在各边缘节点及全局的有线传输时间（跨节点卸载时）   跨边缘节点卸载时的有线传输开销（车辆先通过无线传输卸载到当前通信范围内的边缘节点e，e再通过有线传输转发到目标边缘节点e’）
        vehicle_wired_transmission_time = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆在各边缘节点及全局的节点内干扰（同一边缘节点内其他车辆的干扰）
        vehicle_intar_edge_inference = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆在各边缘节点及全局的节点间干扰（其他边缘节点车辆的干扰）
        vehicle_inter_edge_inference = np.zeros((self._config.vehicle_number, self._config.edge_number + 1))
        # 车辆到各边缘节点的传输功率分配矩阵
        vehicle_edge_transmission_power = np.zeros((self._config.vehicle_number, self._config.edge_number))
        # 车辆到边缘节点的任务分配矩阵（指示任务分配到哪个边缘节点）
        vehicle_edge_task_assignment = np.zeros((self._config.vehicle_number, self._config.edge_number))
        # 车辆到边缘节点的计算资源分配矩阵
        vehicle_edge_computation_resources = np.zeros((self._config.vehicle_number, self._config.edge_number))

        # 累积奖励和性能指标计数器
        cumulative_reward = 0 # 累积奖励
        successful_serviced_number = 0 # 成功处理的任务数
        task_required_number = 0# 总请求任务数
        task_offloaded_number = 0# 卸载到其他边缘节点的任务数

        # 调用凸优化方法计算传输功率分配
        vehicle_edge_transmission_power = self.get_transmission_power_with_convex_optimization()

        # 处理任务分配逻辑（基于动作决策）
        for edge_index in range(self._config.edge_number):
            # 当前边缘节点覆盖的车辆索引（实际有任务的车辆）
            vehicle_index_within_edge = self._vehicle_index_within_edges[edge_index][self._time_slots.now()]
            # 当前边缘节点可观测到的车辆索引（用于决策的车辆范围）
            vehicle_observed_index_within_edge = self._vehicle_observed_index_within_edges[edge_index][self._time_slots.now()]
            # 可观测车辆数量
            vehicle_number_within_edge = len(vehicle_observed_index_within_edge)
            # 获取当前边缘节点对象
            the_edge = self._edge_list.get_edge_by_index(edge_index)
            # 解析当前边缘节点的任务分配动作：重塑为（每边缘节点车辆数，边缘节点数）
            task_assignment = np.array(actions[edge_index, :])
            task_assignment = np.reshape(task_assignment, newshape=(self._config.vehicle_number_within_edges, self._config.edge_number))
            # 遍历可观测车辆，分配任务到目标边缘节点
            for i in range(int(vehicle_number_within_edge)):
                # 选择动作概率最大的边缘节点作为处理节点
                processing_edge_index = int(task_assignment[i, :].argmax())
                
                vehicle_index = vehicle_observed_index_within_edge[i]
                # 检查车辆在当前时间片是否有任务请求
                if self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now()) != -1:
                    # 标记任务分配关系
                    vehicle_edge_task_assignment[vehicle_index][processing_edge_index] = 1
                    # 若任务分配到其他边缘节点（跨边缘卸载），计算当前边缘节点e到别的边缘节点e'的有线传输时间
                    if processing_edge_index != edge_index:
                        task_offloaded_number += 1 # 累计跨边缘卸载任务数
                        # 获取任务信息
                        task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now())
                        data_size = self._task_list.get_task_by_index(task_index).get_data_size()
                        # 计算有线传输时间（基于距离和传输速率）
                        wired_transmission_time = data_size / self._config.wired_transmission_rate * self._config.wired_transmission_discount * \
                                the_edge.get_edge_location().get_distance(self._edge_list.get_edge_by_index(processing_edge_index).get_edge_location())
                        # 记录有线传输时间   ????v与e之间有线？
                        for e in range(self._config.edge_number + 1):
                            vehicle_wired_transmission_time[vehicle_index, e] = wired_transmission_time
        # 计算资源分配：基于凸优化分配边缘节点的计算资源（基于凸优化的比例分配）
        for edge_index in range(self._config.edge_number):
            # 当前边缘节点的计算能力
            edge_computing_speed = self._edge_list.get_edge_by_index(edge_index).get_computing_speed()
            # 当前边缘节点已占用的计算资源
            edge_occupied_computing_speed = self._occupied_computing_resources[edge_index][self._time_slots.now()]
            # 统计分配到当前边缘节点的任务数
            task_sum = int(np.sum(vehicle_edge_task_assignment[:, edge_index]))
            # 获取分配到当前边缘节点的车辆索引
            task_vehicle_index = np.where(vehicle_edge_task_assignment[:, edge_index] == 1)[0]

            # 基于凸优化的计算资源分配（平方根比例法，平衡任务数据量和计算周期）
            task_computation_resource_allocation = np.zeros((task_sum, ))
            for i in range(task_sum):
                vehicle_index = task_vehicle_index[i]
                # 获取任务的计算需求
                task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now())
                data_size = self._task_list.get_task_by_index(task_index).get_data_size()
                computation_cycles = self._task_list.get_task_by_index(task_index).get_computation_cycles()
                # 凸优化分配因子：基于计算需求的平方根（平衡任务大小差异）
                task_computation_resource_allocation[i] = np.sqrt(edge_computing_speed * data_size * computation_cycles)
            # 归一化分配因子，确保总和为1，得到最终分配比例
            new_task_computation_resource_allocation = (task_computation_resource_allocation) / np.sum((task_computation_resource_allocation))
            #  为每个任务分配计算资源并计算执行时间
            for i in range(task_sum):
                vehicle_index = task_vehicle_index[i]
                if self._occuiped:# 考虑已占用资源
                    if edge_computing_speed - edge_occupied_computing_speed <= 0:
                        # 无剩余资源，分配0
                        vehicle_edge_computation_resources[vehicle_index][edge_index] = 0
                    else:
                        # 按比例分配剩余资源
                        vehicle_edge_computation_resources[vehicle_index][edge_index] = new_task_computation_resource_allocation[i] * (edge_computing_speed - edge_occupied_computing_speed)
                else:
                    # 不考虑已占用资源，分配总资源
                    vehicle_edge_computation_resources[vehicle_index][edge_index] = new_task_computation_resource_allocation[i] * edge_computing_speed
                # 计算任务执行时间
                task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now())
                data_size = self._task_list.get_task_by_index(task_index).get_data_size()
                computation_cycles = self._task_list.get_task_by_index(task_index).get_computation_cycles()
                if vehicle_edge_computation_resources[vehicle_index][edge_index] != 0:
                    # 执行时间 = 总计算量 / 分配的计算资源
                    if float(data_size * computation_cycles / vehicle_edge_computation_resources[vehicle_index][edge_index]) < punished_time:
                        vehicle_execution_time[vehicle_index, -1] = float(data_size * computation_cycles / vehicle_edge_computation_resources[vehicle_index][edge_index])
                    else:# 若超过惩罚时间则取惩罚时间
                        vehicle_execution_time[vehicle_index, -1] = punished_time
                else:# 无资源分配，取惩罚时间
                    vehicle_execution_time[vehicle_index, -1] = punished_time
                # 记录各边缘节点对应的执行时间（当前节点设为惩罚时间，其他节点复用全局值）
                for e in range(self._config.edge_number):  # e is the edge node which do nothing
                    if e == edge_index:
                        vehicle_execution_time[vehicle_index, e] = punished_time
                    else:
                        vehicle_execution_time[vehicle_index, e] = vehicle_execution_time[vehicle_index, -1]
                # 更新资源占用状态（标记未来时间片的计算资源占用）
                if self._occuiped:
                    if vehicle_edge_computation_resources[vehicle_index][edge_index] != 0:
                        # 计算资源占用时长
                        occupied_time = int(np.floor(data_size * computation_cycles / vehicle_edge_computation_resources[vehicle_index][edge_index]))
                        if self._occuiped and occupied_time > 0:
                            start_time = int(self._time_slots.now() + 1)
                            end_time = int(self._time_slots.now() + occupied_time + 1)
                            # 更新时间片内的资源占用
                            if end_time < self._config.time_slot_number:
                                for i in range(start_time, end_time):
                                    self._occupied_computing_resources[edge_index][i] += vehicle_edge_computation_resources[vehicle_index][edge_index]
                            else:
                                for i in range(start_time, int(self._config.time_slot_number)):
                                    self._occupied_computing_resources[edge_index][i] += vehicle_edge_computation_resources[vehicle_index][edge_index]
            
        """计算干扰（节点内干扰和节点间干扰）"""
        for edge_index in range(self._config.edge_number):
            
            vehicle_index_within_edge = self._vehicle_index_within_edges[edge_index][self._time_slots.now()]
            
            edge_inter_interference = np.zeros((self._config.edge_number))
            
            for other_edge_index in range(self._config.edge_number):
                if other_edge_index != edge_index:
                    vehicle_index_within_other_edge = self._vehicle_index_within_edges[other_edge_index][self._time_slots.now()]
                    for other_vehicle_index in vehicle_index_within_other_edge:
                        other_channel_condition = self._channel_condition_matrix[other_vehicle_index][edge_index][self._time_slots.now()]
                        inter_interference = np.power(np.absolute(other_channel_condition), 2) * cover_mW_to_W(vehicle_edge_transmission_power[other_vehicle_index][other_edge_index])
                        edge_inter_interference[other_edge_index] += inter_interference
            
            if vehicle_index_within_edge != []:
                for vehicle_index in vehicle_index_within_edge:
                    for e in range(self._config.edge_number):
                        vehicle_inter_edge_inference[vehicle_index, -1] += edge_inter_interference[e]
                        for other_edge_index in range(self._config.edge_number):
                            if e == other_edge_index:
                                vehicle_inter_edge_inference[vehicle_index, other_edge_index] += 0
                            else:
                                vehicle_inter_edge_inference[vehicle_index, other_edge_index] += edge_inter_interference[e]
                    channel_condition = self._channel_condition_matrix[vehicle_index][edge_index][self._time_slots.now()]
                    for other_vehicle_index in vehicle_index_within_edge:
                        if other_vehicle_index != vehicle_index:
                            other_channel_condition = self._channel_condition_matrix[other_vehicle_index][edge_index][self._time_slots.now()]
                            if other_channel_condition < channel_condition:
                                vehicle_intar_edge_inference[vehicle_index, -1] += np.power(np.absolute(other_channel_condition), 2) * cover_mW_to_W(vehicle_edge_transmission_power[other_vehicle_index][edge_index])
                    for e in range(self._config.edge_number):
                        if e == edge_index:
                            vehicle_intar_edge_inference[vehicle_index, e] = 0
                        else:
                            vehicle_intar_edge_inference[vehicle_index, e] = vehicle_intar_edge_inference[vehicle_index, -1]
                            
        """Compute the SINR and transimission time"""
        for edge_index in range(self._config.edge_number):
            if self._vehicle_index_within_edges[edge_index][self._time_slots.now()] != []:
                for vehicle_index in self._vehicle_index_within_edges[edge_index][self._time_slots.now()]:
                    task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now())
                    data_size = self._task_list.get_task_by_index(task_index).get_data_size()
                    
                    for e in range(self._config.edge_number):
                        if e == edge_index:
                            vehicle_transmission_time[vehicle_index, e] = punished_time
                        else:
                            vehicle_SINR[vehicle_index, e] = compute_SINR(
                                white_gaussian_noise=self._config.white_gaussian_noise, 
                                channel_condition=self._channel_condition_matrix[vehicle_index][edge_index][self._time_slots.now()],
                                transmission_power=vehicle_edge_transmission_power[vehicle_index][edge_index],
                                intra_edge_interference=vehicle_intar_edge_inference[vehicle_index][e],
                                inter_edge_interference=vehicle_inter_edge_inference[vehicle_index][e],)
                            transmission_rate = compute_transmission_rate(
                                SINR=vehicle_SINR[vehicle_index, e], 
                                bandwidth=self._config.edge_bandwidth)
                            if transmission_rate != 0:
                                if float(data_size / transmission_rate) < punished_time:
                                    vehicle_transmission_time[vehicle_index, e] = float(data_size / transmission_rate)
                                else:
                                    vehicle_transmission_time[vehicle_index, e] = punished_time
                            else:
                                vehicle_transmission_time[vehicle_index, e] = punished_time
                    
                    vehicle_SINR[vehicle_index, -1] = compute_SINR(
                        white_gaussian_noise=self._config.white_gaussian_noise, 
                        channel_condition=self._channel_condition_matrix[vehicle_index][edge_index][self._time_slots.now()],
                        transmission_power=vehicle_edge_transmission_power[vehicle_index][edge_index],
                        intra_edge_interference=vehicle_intar_edge_inference[vehicle_index][-1],
                        inter_edge_interference=vehicle_inter_edge_inference[vehicle_index][-1],)
                    
                    transmission_rate = compute_transmission_rate(
                        SINR=vehicle_SINR[vehicle_index, -1], 
                        bandwidth=self._config.edge_bandwidth)
                    
                    if transmission_rate != 0:
                        if float(data_size / transmission_rate) < punished_time:
                            vehicle_transmission_time[vehicle_index, -1] = float(data_size / transmission_rate)
                        else:
                            vehicle_transmission_time[vehicle_index, -1] = punished_time
                    else:
                        vehicle_transmission_time[vehicle_index, -1] = punished_time
                    
                    # myapp.debug(f"data_size: {data_size}")
                    # myapp.debug(f"transmission_rate: {transmission_rate}")
                    # myapp.debug(f"transmission_time: {data_size / transmission_rate}")
                    # print("data_size: ", data_size)
                    # print("transmission_rate: ", transmission_rate)
                    # print("transmission_time: ", data_size / transmission_rate)
                    
                    if self._occuiped:
                        if transmission_rate != 0:
                            occupied_time = int(np.floor(data_size / transmission_rate))
                            if self._occuiped and occupied_time > 0:
                                start_time = int(self._time_slots.now() + 1)
                                end_time = int(self._time_slots.now() + occupied_time + 1)
                                if end_time < self._config.time_slot_number:
                                    for i in range(start_time, end_time):
                                        self._occupied_power[edge_index][i] += vehicle_edge_transmission_power[vehicle_index][edge_index]
                                else:
                                    for i in range(start_time, int(self._config.time_slot_number)):
                                        self._occupied_power[edge_index][i] += vehicle_edge_transmission_power[vehicle_index][edge_index]        

        successful_serviced = np.zeros(self._config.edge_number + 1)    
        
        service_time = np.zeros(self._config.edge_number + 1)        
        rewards = np.zeros(self._config.edge_number + 1)
        edge_task_requested_number = np.zeros(self._config.edge_number)
    
        average_transmision_time = 0
        average_wired_transmission_time = 0        
        average_execution_time = 0
        
        for edge_index in range(self._config.edge_number):
            if self._vehicle_index_within_edges[edge_index][self._time_slots.now()] != []:
                for vehicle_index in self._vehicle_index_within_edges[edge_index][self._time_slots.now()]:
                    task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index).get_requested_task_by_slot_index(self._time_slots.now())
                    task_required_number += 1
                    task_service_time = vehicle_transmission_time[vehicle_index, -1] + vehicle_wired_transmission_time[vehicle_index, -1] + vehicle_execution_time[vehicle_index, -1]
                    average_transmision_time += vehicle_transmission_time[vehicle_index, -1]
                    average_wired_transmission_time += vehicle_wired_transmission_time[vehicle_index, -1]
                    average_execution_time += vehicle_execution_time[vehicle_index, -1]
                    service_time[-1] += task_service_time
                    if task_service_time <= self._task_list.get_task_by_index(task_index).get_delay_threshold():
                        successful_serviced_number += 1
                        successful_serviced[-1] += 1               
                    for e in range(self._config.edge_number):
                        if e != edge_index:
                            edge_task_requested_number[e] += 1
                            task_service_time = vehicle_transmission_time[vehicle_index, e] + vehicle_wired_transmission_time[vehicle_index, e] + vehicle_execution_time[vehicle_index, e]
                            service_time[e] += task_service_time
                            if task_service_time <= self._task_list.get_task_by_index(task_index).get_delay_threshold():
                                successful_serviced[e] += 1      

        rewards[-1] = successful_serviced[-1] / task_required_number
        for edge_index in range(self._config.edge_number):
            rewards[edge_index] = successful_serviced[edge_index] / task_required_number
        for edge_index in range(self._config.edge_number):
            rewards[edge_index] = rewards[-1] - rewards[edge_index]
    
        
        cumulative_reward = successful_serviced[-1] / task_required_number
        
        average_vehicle_SINR = np.sum(vehicle_SINR[:, -1])
        
        average_vehicle_intar_interference = np.sum(vehicle_intar_edge_inference[:, -1])
        average_vehicle_inter_interference = np.sum(vehicle_inter_edge_inference[:, -1])
        average_vehicle_interference = average_vehicle_intar_interference + average_vehicle_inter_interference
                
        average_service_time = average_transmision_time + average_wired_transmission_time + average_execution_time
        
        # print("successful_serviced_number: ", successful_serviced_number)
        # print("task_required_number: ", task_required_number)
        
        return rewards, cumulative_reward, average_vehicle_SINR, average_vehicle_intar_interference, average_vehicle_inter_interference, average_vehicle_interference, average_transmision_time, average_wired_transmission_time, average_execution_time, average_service_time, successful_serviced_number, task_offloaded_number, task_required_number
    

    """Define the action spaces of edge in critic network."""
    def critic_network_action_spec(self) -> specs.BoundedArray:
        """Define and return the action space."""
        critic_network_action_shape = (self._config.critic_network_action_size, )
        return specs.BoundedArray(
            shape=(critic_network_action_shape),
            dtype=float,
            minimum=np.zeros(critic_network_action_shape),
            maximum=np.ones(critic_network_action_shape),
            name='critic_actions',
        )

    """Define the gloabl observation spaces."""
    def observation_spec(self) -> specs.BoundedArray:
        """Define and return the observation space."""
        if self._occuiped:
            observation_size = self._config.observation_size
            if not self._for_mad5pg:
                observation_size -= 2
            observation_shape = (self._config.edge_number, observation_size)
            if self._flatten_space:
                observation_shape = (self._config.edge_number * observation_size, ) 
        else:
            observation_size = self._config.observation_size - 2 * self._config.edge_number
            if not self._for_mad5pg:
                observation_size -= 2
            observation_shape = (self._config.edge_number, observation_size)
            if self._flatten_space:
                observation_shape = (self._config.edge_number * observation_size, )
        return specs.BoundedArray(
            shape=observation_shape,
            dtype=float,
            minimum=np.zeros(observation_shape),
            maximum=np.ones(observation_shape),
            name='observations'
        )
    
    def edge_observation_spec(self) -> specs.BoundedArray:
        """Define and return the observation space."""
        if self._occuiped:
            observation_size = self._config.observation_size
            if not self._for_mad5pg:
                observation_size -= 2
        else:
            observation_size = self._config.observation_size - 2 * self._config.edge_number
            if not self._for_mad5pg:
                observation_size -= 2
        observation_shape = (observation_size, )
        return specs.BoundedArray(
            shape=observation_shape,
            dtype=float,
            minimum=np.zeros(observation_shape),
            maximum=np.ones(observation_shape),
            name='edge_observations'
        )
    
    """Define the gloabl action spaces."""
    def action_spec(self) -> specs.BoundedArray:
        """Define and return the action space."""
        action_shape = (self._config.edge_number, self._config.action_size)
        if self._flatten_space:
            action_shape = (self._config.edge_number * self._config.action_size, )
        return specs.BoundedArray(
            shape=action_shape,
            dtype=float,
            minimum=np.zeros(action_shape),
            maximum=np.ones(action_shape),
            name='actions'
        )

    def edge_action_spec(self) -> specs.BoundedArray:
        """Define and return the action space."""
        action_shape = (self._config.action_size, )
        return specs.BoundedArray(
            shape=action_shape,
            dtype=float,
            minimum=np.zeros(action_shape),
            maximum=np.ones(action_shape),
            name='actions'
        )
    
    def reward_spec(self):
        """Define and return the reward space."""
        reward_shape = (self._config.reward_size, )
        return specs.Array(
            shape=reward_shape, 
            dtype=float, 
            name='rewards'
        )
    
    def _observation(self) -> np.ndarray:
        """Return the observation of the environment."""
        """
        observation_shape = (self._config.edge_number, self._config.observation_size)
        The observation space is the location, task size, and computation cycles of each vehicle, then the aviliable transmission power, and computation resoucers
        """
        if self._occuiped:
            observation_size = self._config.observation_size
            if not self._for_mad5pg:
                observation_size -= 2
        else:
            observation_size = self._config.observation_size - 2 * self._config.edge_number
            if not self._for_mad5pg:
                observation_size -= 2
        # print("self._config.observation_size: ", self._config.observation_size)
        # print("self._for_mad5pg: ", self._for_mad5pg)
        # print("observation_size: ", observation_size)
        observation = np.zeros(shape=(self._config.edge_number, observation_size))
        
        for j in range(self._config.edge_number):
            vehicle_observed_index_within_edges = self._vehicle_observed_index_within_edges[j][self._time_slots.now()]
            vehicle_index_within_edges = self._vehicle_index_within_edges[j][self._time_slots.now()]
            vehicle_number_in_edge = len(vehicle_observed_index_within_edges)
            index = 0
            # if vehicle_number_in_edge != 3:
            #     print("vehicle_number_in_edge: ", len(vehicle_index_within_edges))
            for i in range(vehicle_number_in_edge):
                try:
                    vehicle_index = vehicle_observed_index_within_edges[i]
                    distance = self._distance_matrix[vehicle_index][j][self._time_slots.now()]
                    task_index = self._vehicle_list.get_vehicle_by_index(vehicle_index=vehicle_index).get_requested_task_by_slot_index(slot_index=self._time_slots.now())
                    data_size = self._task_list.get_task_by_index(task_index=task_index).get_data_size()
                    computing_cycles = self._task_list.get_task_by_index(task_index=task_index).get_computation_cycles()
                    delay_threshold = self._task_list.get_task_by_index(task_index=task_index).get_delay_threshold()
                    observation[j][index] = float(vehicle_index / self._config.vehicle_number)
                    index += 1
                    observation[j][index] = float(distance / self._config.communication_range)
                    index += 1
                    if task_index == -1:
                        observation[j][index] = 0
                        index += 1
                        observation[j][index] = 0
                        index += 1
                        # observation[j][index] = 0
                        # index += 1
                        observation[j][index] = 0
                        index += 1
                    else:
                        observation[j][index] = 1
                        index += 1
                        observation[j][index] = float((data_size - self._config.task_minimum_data_size) / (self._config.task_maximum_data_size - self._config.task_minimum_data_size))
                        index += 1
                        # observation[j][index] = float((computing_cycles  - self._config.task_minimum_computation_cycles) / (self._config.task_maximum_computation_cycles - self._config.task_minimum_computation_cycles))
                        # index += 1
                        observation[j][index] = float((delay_threshold - self._config.task_minimum_delay_thresholds) / (self._config.task_maximum_delay_thresholds - self._config.task_minimum_delay_thresholds))
                        index += 1
                except IndexError:
                    pass
            # print("index 1: ", index)
            index = self._config.vehicle_number_within_edges * 5
            for i in range(self._config.edge_number):
                edge_compuation_speed = self._edge_list.get_edge_by_index(edge_index=i).get_computing_speed()
                observation[j][index] = float((edge_compuation_speed - self._config.edge_minimum_computing_cycles)/ (self._config.edge_maximum_computing_cycles - self._config.edge_minimum_computing_cycles))
                index += 1
            # print("index 2: ", index)
            if self._occuiped and not self._for_mad5pg:
                for i in range(self._config.edge_number):
                    observation[j][index] = self._occupied_power[i][self._time_slots.now()] / ( 1.01 * self._config.edge_power)
                    index += 1
                    observation[j][index] = self._occupied_computing_resources[i][self._time_slots.now()] / ( 1.01 * self._config.edge_maximum_computing_cycles)
                    index += 1
            if self._for_mad5pg and not self._occuiped:
                observation[j][-2] = self._time_slots.now() / (self._config.time_slot_number - 1)
                observation[j][-1] = j / (self._config.edge_number - 1)
            # print("index 3: ", index)
            if self._occuiped and self._for_mad5pg:
                for i in range(self._config.edge_number):
                    observation[j][index] = self._occupied_power[i][self._time_slots.now()] / ( 1.01 * self._config.edge_power)
                    index += 1
                    observation[j][index] = self._occupied_computing_resources[i][self._time_slots.now()] / ( 1.01 * self._config.edge_maximum_computing_cycles)
                    index += 1
                observation[j][-2] = self._time_slots.now() / (self._config.time_slot_number - 1)
                observation[j][-1] = j / (self._config.edge_number - 1)
        if self._flatten_space:
            if self._occuiped:
                observation_size = self._config.observation_size
                if not self._for_mad5pg:
                    observation_size -= 2
                    observation = np.reshape(observation, newshape=(self._config.edge_number * observation_size, ))
                else:
                    observation = np.reshape(observation, newshape=(self._config.edge_number * observation_size, ))
            else:
                observation_size = self._config.observation_size - 2 * self._config.edge_number
                if not self._for_mad5pg:
                    observation_size -= 2
                    observation = np.reshape(observation, newshape=(self._config.edge_number * observation_size, ))
                else:
                    observation = np.reshape(observation, newshape=(self._config.edge_number * observation_size, ))
        
        # print("observation: ")
        # print(observation)
        
        return observation


Array = specs.Array
BoundedArray = specs.BoundedArray
DiscreteArray = specs.DiscreteArray


class EnvironmentSpec(NamedTuple):
    """Full specification of the domains used by a given environment."""
    observations: NestedSpec
    edge_observations: NestedSpec
    critic_actions: NestedSpec
    actions: NestedSpec
    edge_actions: NestedSpec
    rewards: NestedSpec
    discounts: NestedSpec


def make_environment_spec(environment: vehicularNetworkEnv) -> EnvironmentSpec:
    """Returns an `EnvironmentSpec` describing values used by an environment."""
    return EnvironmentSpec(
        observations=environment.observation_spec(),
        edge_observations=environment.edge_observation_spec(),
        critic_actions=environment.critic_network_action_spec(),
        actions=environment.action_spec(),
        edge_actions=environment.edge_action_spec(),
        rewards=environment.reward_spec(),
        discounts=environment.discount_spec())
    

def define_size_of_spaces(
    vehicle_number_within_edges: int,
    edge_number: int,
    task_assigned_number: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """The action space is task assignment"""
    # action_size for mad4pg
    action_size = vehicle_number_within_edges * edge_number
    
    # action_size = vehicle_number_within_edges + vehicle_number_within_edges * edge_number
    
    """The observation space is the location, task size, computing cycles of each vehicle, then the aviliable transmission power, and computation resoucers"""
    observation_size = vehicle_number_within_edges * 5 + edge_number * 3 + 2
    
    """The reward space is the reward of each edge node and the gloabl reward
    reward[-1] is the global reward.
    reward[0:edge_number] are the edge rewards.
    """
    reward_size = edge_number + 1
    
    """Defined the shape of the action space in critic network"""
    critici_network_action_size = edge_number * action_size
    
    return action_size, observation_size, reward_size, critici_network_action_size

    
def init_distance_matrix_and_radio_coverage_matrix(
    env_config: env_config,
    vehicle_list: vehicleList,
    edge_list: edgeList,
) -> Tuple[np.ndarray, np.ndarray, List[List[List[int]]]]:
    """Initialize the distance matrix and radio coverage."""
    matrix_shpae = (env_config.vehicle_number, env_config.edge_number, env_config.time_slot_number)
    distance_matrix = np.zeros(matrix_shpae)
    channel_condition_matrix = [[[[] for _ in range(env_config.time_slot_number)] for _ in range(env_config.edge_number)] for _ in range(env_config.vehicle_number)]
    """Get the radio coverage information of each edge node."""
    vehicle_index_within_edges = [[[] for __ in range(env_config.time_slot_number)] for _ in range(env_config.edge_number)]
    vehicle_observed_index_within_edges = [[[] for __ in range(env_config.time_slot_number)] for _ in range(env_config.edge_number)]
    for i in range(env_config.vehicle_number):
        for j in range(env_config.edge_number):
            for k in range(env_config.time_slot_number):
                distance = vehicle_list.get_vehicle_by_index(i).get_distance_between_edge(k, edge_list.get_edge_by_index(j).get_edge_location())
                distance_matrix[i][j][k] = distance
                channel_condition_matrix[i][j][k] = compute_channel_gain(
                    rayleigh_distributed_small_scale_fading=generate_complex_normal_distribution(),
                    distance=distance,
                    path_loss_exponent=env_config.path_loss_exponent,
                )
                if distance_matrix[i][j][k] <= env_config.communication_range:
                    requested_task_index = vehicle_list.get_vehicle_by_index(i).get_requested_task_by_slot_index(k)
                    vehicle_observed_index_within_edges[j][k].append(i)
                    if requested_task_index != -1:
                        vehicle_index_within_edges[j][k].append(i)
    return distance_matrix, channel_condition_matrix, vehicle_index_within_edges, vehicle_observed_index_within_edges
    