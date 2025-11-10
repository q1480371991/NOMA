import sys
# 将项目根目录添加到系统路径，确保其他模块（如Environment.utilities）可以被正确导入
# sys.path.append(r"/home/neardws/Documents/Game-Theoretic-Deep-Reinforcement-Learning/")
sys.path.append(r"D:\lxl\2025\code\origin_code\Game-Theoretic-Deep-Reinforcement-Learning-main\\")
from Environment.utilities import vehicleTrajectoriesProcessor

if __name__ == "__main__":
    """Vehicle Trajectories Processor related."""
    """车辆轨迹轨迹处理相关的主程序入口"""
    # 输入的原始轨迹轨迹CSV文件路径（来自滴滴GAIA开放数据集）
    trajectories_file_name: str = '../CSV/gps_20161116'
    longitude_min: float = 104.04565967220308 # 感兴趣区域的最小经度（地理边界）
    latitude_min: float = 30.654605745741608# 感兴趣区域的最小纬度（地理边界）
    trajectories_time_start: str = '2016-11-16 23:00:00'# 轨迹数据的时间范围起点
    trajectories_time_end: str = '2016-11-16 23:05:00'# 轨迹数据的时间范围终点
    trajectories_out_file_name: str = '../CSV/trajectories_20161116_2300_2305'# 处理后的轨迹数据输出文件路径
    edge_number: int = 9# 边缘节点数量（用于网格划分区域）
    communication_range: float = 500# 通信范围（米），用于确定车辆与边缘节点的覆盖关系

    processor = vehicleTrajectoriesProcessor(# 初始化轨迹处理器实例
        file_name=trajectories_file_name, # 输入原始轨迹文件
        longitude_min=longitude_min, # 区域最小经度
        latitude_min=latitude_min, # 区域最小纬度
        edge_number=edge_number,# 边缘节点数量
        map_width=3000.0,# 地图宽度（米）
        communication_range=communication_range,# 通信范围
        time_start=trajectories_time_start,# 时间范围起点
        time_end=trajectories_time_end, # 时间范围终点
        out_file=trajectories_out_file_name,# 输出文件路径
    )    
    # 处理器初始化时会自动调用process方法，完成轨迹数据的处理和输出
