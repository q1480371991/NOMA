import pandas as pd
import numpy as np
import time

# 定义车辆轨迹处理器类，用于处理GPS轨迹数据
class vehicleTrajectoriesProcessor(object):
    def __init__(
        self, 
        file_name: str, 
        longitude_min: float, 
        latitude_min: float,
        edge_number: int,
        map_width: float,
        communication_range: float,
        time_start: str, 
        time_end: str, 
        out_file: str) -> None:
        """类的构造函数，初始化处理所需的参数并触发数据处理流程
        参数说明：
            file_name: 待处理的文件路径，例如'/CSV/gps_20161116'（来源：滴滴出行Gaia开放数据集）
            longitude_min: 边界框的最小经度，例如104.04565967220308
            latitude_min: 边界框的最小纬度，例如30.654605745741608
            map_width: 边界框的宽度（单位：米），例如500
            time_start: 处理的起始时间，例如'2016-11-16 08:00:00'
            time_end: 处理的结束时间，例如'2016-11-16 08:05:00'
            out_file: 输出文件的路径，例如'/CSV/gps_20161116_processed.csv'
            output_analysis: 是否输出分析结果（可选参数，默认False）
        """
        """
        Args:
            file_name: the name of the file to be processed. 
                e.g., '/CSV/gps_20161116', source: Didi chuxing gaia open dataset initiative
            longitude_min: the minimum longitude of the bounding box. e.g., 104.04565967220308
            latitude_min: the minimum latitude of the bounding box. e.g., 30.654605745741608
            map_width: the width of the bounding box. e.g., 500 (meters)
            time_start: the start time. e.g., '2016-11-16 08:00:00'
            time_end: the end time. e.g., '2016-11-16 08:05:00'
            out_file: the name of the output file.  e.g., '/CSV/gps_20161116_processed.csv'
        """
        # 初始化实例变量
        self._file_name = file_name
        # 将GCJ02坐标系的经纬度转换为WGS84坐标系
        self._longitude_min, self._latitude_min = self.gcj02_to_wgs84(longitude_min, latitude_min)
        self._map_width = map_width
        self._communication_range = communication_range# 边缘节点通信范围
        self._time_start = time_start
        self._time_end = time_end
        self._out_file = out_file
        
        self._edge_number = edge_number # 边缘节点总数

        # 计算宽度方向的边缘节点数量(取平方根，假设网格为正方形)
        self._edge_number_in_width = int(np.sqrt(self._edge_number))

        # 初始化经度和纬度数组，用于存储每个网格的起始坐标
        longitudes = np.zeros(self._edge_number_in_width)
        latitudes = np.zeros(self._edge_number_in_width)
        longitudes[0] = self._longitude_min# 第一个网格的起始经度
        latitudes[0] = self._latitude_min# 第一个网格的起始纬度
        # 计算每个网格的起始坐标(基于通信范围的2倍作为网格边长)
        for i in range(1, self._edge_number_in_width):
            longitudes[i], latitudes[i] = self.get_longitude_and_latitude_max(longitudes[i-1], latitudes[i-1], communication_range * 2)
        # 对每个网格区域分别进行数据处理
        for i in range(self._edge_number_in_width):
            for j in range(self._edge_number_in_width):
                self.process(
                    communication_range=self._communication_range, 
                    longitude_min=longitudes[i], 
                    latitude_min=latitudes[j], 
                    out_file=self._out_file + '_' + str(i) + '_' + str(j) + '.csv'
                )

    def get_longitude_and_latitude_max(self, longitude_min, latitude_min, map_width) -> tuple:
        """
               计算给定起始经纬度和距离下的最大经纬度坐标
               功能：根据起始点经纬度和指定距离(米)，计算对角线终点的经纬度
               应用场景：确定每个网格的边界范围
               参数：
                   longitude_min: 起始点经度
                   latitude_min: 起始点纬度
                   map_width: 距离(米)，用于计算终点坐标
               返回：
                   tuple: (最大经度, 最大纬度)
        """
        longitude_max = longitude_min# 初始化最大经度为起始经度
        latitude_max = latitude_min# 初始化最大纬度为起始纬度
        precision = 5 * 1e-1   # 精度控制：0.5米
        # 距离换算说明(经验值)：
        """
        += 1e-2 add 1467 meters
        += 1e-3 add 147 meters
        += 1e-4 add 15 meters
        += 1e-5 add 1 meter
        += 1e-6 add 0.25 meters
        """
        # 计算对角线距离(网格为正方形，对角线长度=√2×边长)
        length = np.sqrt(2) * map_width
        # 迭代调整最大经纬度，直到达到目标距离
        while(True):
            # 计算当前两点之间的实际距离
            distance = self.get_distance(longitude_min, latitude_min, longitude_max, latitude_max)
            # 达到精度要求则退出循环
            if np.fabs(distance - length) < precision:
                break
            # 根据当前误差大小，选择不同的步长调整经纬度
            if np.fabs(distance - length) > 2000.0:
                longitude_max += 1e-2
                latitude_max += 1e-2
            if np.fabs(distance - length) > 150.0 and np.fabs(distance - length) <= 2000.0:
                longitude_max += 1e-3
                latitude_max += 1e-3
            if np.fabs(distance - length) > 15.0 and np.fabs(distance - length) <= 150.0:
                longitude_max += 1e-4
                latitude_max += 1e-4
            if np.fabs(distance - length) > 1.0 and np.fabs(distance - length) <= 15.0:
                longitude_max += 1e-5
                latitude_max += 1e-5
            if np.fabs(distance - length) <= 1.0:
                longitude_max += 1e-6
                latitude_max += 1e-6
        return longitude_max, latitude_max

    def process(self, communication_range, longitude_min, latitude_min, out_file) -> None:
        """
                核心处理函数：加载原始数据，进行过滤、转换和补全，并输出处理结果
                参数：
                    communication_range: 通信范围(米)
                    longitude_min: 区域最小经度
                    latitude_min: 区域最小纬度
                    out_file: 输出文件路径
        """
        # 时间格式定义
        time_style = "%Y-%m-%d %H:%M:%S"
        # 将字符串时间转换为时间元组，再转换为时间戳(秒)
        time_start_array = time.strptime(self._time_start, time_style)
        time_end_array = time.strptime(self._time_end, time_style)
        time_start = int(time.mktime(time_start_array))
        time_end = int(time.mktime(time_end_array))
        # 读取CSV文件
        df = pd.read_csv(
            self._file_name, 
            names=['vehicle_id', 'order_number', 'time', 'longitude', 'latitude'], 
            header=0
        )
        # 数据清洗
        df.drop(df.columns[[1]], axis=1, inplace=True) # 删除订单号列(不需要)
        df.dropna(axis=0)# 删除包含缺失值的行
        # 计算当前网格的最大经纬度(通信范围的2倍为边长)
        longitude_max, latitude_max = self.get_longitude_and_latitude_max(longitude_min, latitude_min, communication_range * 2)
        # 数据过滤：保留指定时空范围内的数据
        df = df[
            (df['longitude'] > longitude_min) & 
            (df['longitude'] < longitude_max) & 
            (df['latitude'] > latitude_min) & 
            (df['latitude'] < latitude_max) & 
            (df['time'] > time_start) & 
            (df['time'] < time_end)]  # 时空范围过滤
        
        # 排序：按车辆ID和时间排序，确保轨迹连续性
        df.sort_values(by=['vehicle_id', 'time'], inplace=True, ignore_index=True)
        # 车辆ID重映射：将原始ID转换为从0开始的连续整数，便于后续处理
        vehicle_number = 0# 新的车辆编号
        old_vehicle_id = None # 记录上一个车辆ID
        for index, row in df.iterrows():

            row = dict(df.iloc[index])# 将当前行转换为字典
            vehicle_id = row['vehicle_id'] # 获取原始车辆ID

            if old_vehicle_id:# 如果是同一辆车，保持编号不变
                if vehicle_id == old_vehicle_id:
                    row['vehicle_id'] = vehicle_number
                    # 坐标转换：GCJ02→WGS84
                    longitude, latitude = self.gcj02_to_wgs84(float(row['longitude']), float(row['latitude']))
                    # 时间转换：相对时间(相对于起始时间的秒数)
                    row['time'] = row['time'] - time_start
                    # 计算相对坐标(x: 距离西边界的水平距离，y: 距离南边界的垂直距离)
                    x = self.get_distance(longitude_min, latitude_min, longitude, latitude_min)
                    y = self.get_distance(longitude_min, latitude_min, longitude_min, latitude)
                    row['longitude'] = x # 替换为相对x坐标
                    row['latitude'] = y # 替换为相对y坐标
                    df.iloc[index] = pd.Series(row) # 更新数据框
                else:
                    # 新的车辆，编号加1
                    vehicle_number += 1
                    row['vehicle_id'] = vehicle_number
                    # 坐标转换：GCJ02→WGS84
                    longitude, latitude = self.gcj02_to_wgs84(float(row['longitude']), float(row['latitude']))
                    # 时间转换：相对时间
                    row['time'] = row['time'] - time_start
                    # 计算相对坐标(x: 距离西边界的水平距离，y: 距离南边界的垂直距离)
                    x = self.get_distance(longitude_min, latitude_min, longitude, latitude_min)
                    y = self.get_distance(longitude_min, latitude_min, longitude_min, latitude)
                    row['longitude'] = x
                    row['latitude'] = y
                    df.iloc[index] = pd.Series(row)
            else:
                # 处理第一辆车
                row['vehicle_id'] = vehicle_number
                # 坐标转换：GCJ02→WGS84
                longitude, latitude = self.gcj02_to_wgs84(float(row['longitude']), float(row['latitude']))
                # 时间转换：相对时间
                row['time'] = row['time'] - time_start
                # 计算相对坐标
                x = self.get_distance(longitude_min, latitude_min, longitude, latitude_min)
                y = self.get_distance(longitude_min, latitude_min, longitude_min, latitude)
                row['longitude'] = x
                row['latitude'] = y
                df.iloc[index] = pd.Series(row)

            old_vehicle_id = vehicle_id # 更新上一个车辆ID

        # 数据补全：填补时间序列中的缺失值，使每个时间点都有数据
        old_row = None# 记录上一行数据
        for index, row in df.iterrows():
            new_row = dict(df.iloc[index]) # 当前行数据
            if old_row:
                # 同一辆车的连续数据
                if old_row['vehicle_id'] == new_row['vehicle_id']:
                    # 计算需要补充的时间点数
                    add_number = int(new_row['time']) - int(old_row['time']) - 1
                    if add_number > 0:
                        # 计算每步的坐标增量(线性插值)
                        add_longitude = (float(new_row['longitude']) - float(old_row['longitude'])) / float(add_number)
                        add_latitude = (float(new_row['latitude']) - float(old_row['latitude'])) / float(add_number)
                        # 生成补充数据并添加到数据框
                        for time_index in range(add_number):
                            df = pd.concat([df, pd.DataFrame({
                                    'vehicle_id': [old_row['vehicle_id']],
                                    'time': [old_row['time'] + time_index + 1],
                                    'longitude': [old_row['longitude'] + (time_index + 1) * add_longitude],
                                    'latitude': [old_row['latitude'] + (time_index + 1) * add_latitude]})],
                                axis=0,
                                ignore_index=True)
                else:
                    # 处理不同车辆的时间间隙
                    # 补充上一辆车在剩余时间内的数据(保持最后位置不变)
                    if old_row['time'] < time_end - time_start:
                        for time_index in range(time_end - time_start - int(old_row['time']) - 1):
                            df = pd.concat([df, pd.DataFrame({
                                    'vehicle_id': [old_row['vehicle_id']],
                                    'time': [old_row['time'] + time_index + 1],
                                    'longitude': [old_row['longitude']],
                                    'latitude': [old_row['latitude']]})],
                                axis=0,
                                ignore_index=True)
                    # 补充当前车辆在起始时间段内的数据(保持初始位置不变)
                    if new_row['time'] > 0:
                        for time_index in range(int(new_row['time'])):
                            df = pd.concat([df, pd.DataFrame({
                                    'vehicle_id': [new_row['vehicle_id']],
                                    'time': [time_index],
                                    'longitude': [new_row['longitude']],
                                    'latitude': [new_row['latitude']]})],
                                axis=0,
                                ignore_index=True)
                old_row = new_row# 更新上一行数据
            else:
                # 处理第一行数据
                # 补充从时间0到第一条记录的时间点数据
                if new_row['time'] > 0:
                    for time_index in range(int(new_row['time'])):
                        df = pd.concat([df, pd.DataFrame({
                                'vehicle_id': [new_row['vehicle_id']],
                                'time': [time_index],
                                'longitude': [new_row['longitude']],
                                'latitude': [new_row['latitude']]})],
                            axis=0,
                            ignore_index=True)
                old_row = new_row# 更新上一行数据
        # 最终排序：确保数据按车辆ID和时间有序
        df.sort_values(by=['vehicle_id', 'time'], inplace=True, ignore_index=True)
        # 保存处理后的数据到CSV文件
        df.to_csv(out_file)

    def get_out_file(self):
        return self._out_file

    def gcj02_to_wgs84(self, lng: float, lat: float):
        """
                GCJ02(火星坐标系)转GPS84坐标系
                说明：GCJ02是中国国内使用的加密坐标系，该方法将其转换为国际通用的WGS84坐标系
                :param lng: 火星坐标系的经度
                :param lat: 火星坐标系的纬度
                :return: 转换后的WGS84坐标系经纬度 [经度, 纬度]
                """
        a = 6378245.0  # 地球椭球长半轴（米），采用克拉索夫斯基椭球参数
        ee = 0.00669342162296594323# 椭球偏心率的平方

        d_lat = self.trans_form_of_lat(lng - 105.0, lat - 35.0)# 纬度偏差
        d_lng = self.trans_form_of_lon(lng - 105.0, lat - 35.0) # 经度偏差
        # 将纬度转换为弧度
        rad_lat = lat / 180.0 * np.pi
        # 计算辅助参数（基于椭球公式）
        magic = np.sin(rad_lat)
        magic = 1 - ee * magic * magic # 椭球校正因子
        sqrt_magic = np.sqrt(magic)
        # 将偏差值从弧度转换为角度（基于椭球模型的校正）
        d_lat = (d_lat * 180.0) / ((a * (1 - ee)) / (magic * sqrt_magic) * np.pi)
        d_lng = (d_lng * 180.0) / (a / sqrt_magic * np.cos(rad_lat) * np.pi)
        # 计算火星坐标系下的实际经纬度（含偏差）
        mg_lat = lat + d_lat
        mg_lng = lng + d_lng
        # 反向计算得到WGS84坐标（通过偏差补偿）
        return [lng * 2 - mg_lng, lat * 2 - mg_lat]

    def trans_form_of_lat(self, lng: float, lat: float):
        """
                计算纬度偏差值（GCJ02相对于WGS84的偏差）
                说明：基于中国区域的加密算法，通过多项式和三角函数组合计算偏差
                :param lng: 相对于基准点（105°E）的经度偏移
                :param lat: 相对于基准点（35°N）的纬度偏移
                :return: 纬度偏差值
        """
        ret = -100.0 + 2.0 * lng + 3.0 * lat + 0.2 * lat * lat + \
            0.1 * lng * lat + 0.2 * np.sqrt(np.fabs(lng))
        ret += (20.0 * np.sin(6.0 * lng * np.pi) + 20.0 *
                np.sin(2.0 * lng * np.pi)) * 2.0 / 3.0
        ret += (20.0 * np.sin(lat * np.pi) + 40.0 *
                np.sin(lat / 3.0 * np.pi)) * 2.0 / 3.0
        ret += (160.0 * np.sin(lat / 12.0 * np.pi) + 320 *
                np.sin(lat * np.pi / 30.0)) * 2.0 / 3.0
        return ret

    def trans_form_of_lon(self, lng: float, lat: float):
        """
        计算经度偏差值（GCJ02相对于WGS84的偏差）
        说明：基于中国区域的加密算法，通过多项式和三角函数组合计算偏差
        :param lng: 相对于基准点（105°E）的经度偏移
        :param lat: 相对于基准点（35°N）的纬度偏移
        :return: 经度偏差值
        """
        ret = 300.0 + lng + 2.0 * lat + 0.1 * lng * lng + \
            0.1 * lng * lat + 0.1 * np.sqrt(np.fabs(lng))
        ret += (20.0 * np.sin(6.0 * lng * np.pi) + 20.0 *
                np.sin(2.0 * lng * np.pi)) * 2.0 / 3.0
        ret += (20.0 * np.sin(lng * np.pi) + 40.0 *
                np.sin(lng / 3.0 * np.pi)) * 2.0 / 3.0
        ret += (150.0 * np.sin(lng / 12.0 * np.pi) + 300.0 *
                np.sin(lng / 30.0 * np.pi)) * 2.0 / 3.0
        return ret

    def get_distance(self, lng1: float, lat1: float, lng2: float, lat2: float) -> float:
        """
                计算地球表面两点之间的直线距离（单位：米）
                采用Haversine公式，基于球体模型计算两点间最短距离
                :param lng1: 第一点经度
                :param lat1: 第一点纬度
                :param lng2: 第二点经度
                :param lat2: 第二点纬度
                :return: 两点间距离（米）
        """
        # 将经纬度从度转换为弧度
        lng1, lat1, lng2, lat2 = map(np.radians, [float(lng1), float(lat1), float(lng2), float(lat2)])
        # 计算经纬度差
        d_lon = lng2 - lng1
        d_lat = lat2 - lat1
        # Haversine公式核心计算
        a = np.sin(d_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(d_lon / 2) ** 2
        # 计算距离（地球半径取6371公里）
        distance = 2 * np.arcsin(np.sqrt(a)) * 6371 * 1000
        # 保留三位小数后转换为米
        distance = round(distance / 1000, 3)
        return distance * 1000

    def get_longitude_min(self) -> float:
        """获取最小经度值"""
        return self._longitude_min
    
    def get_longitude_max(self) -> float:
        """获取最大经度值"""
        return self._longitude_max

    def get_latitude_min(self) -> float:
        """获取最小纬度值"""
        return self._latitude_min

    def get_latitude_max(self) -> float:
        """获取最大纬度值"""
        return self._latitude_max
    
def compute_channel_gain(
    rayleigh_distributed_small_scale_fading: np.ndarray,
    distance: float,
    path_loss_exponent: int,
) -> np.ndarray:
    """
       计算信道增益
       说明：结合瑞利分布的小尺度衰落和距离相关的路径损耗
       :param rayleigh_distributed_small_scale_fading: 瑞利分布的小尺度衰落因子
       :param distance: 传输距离（米）
       :param path_loss_exponent: 路径损耗指数（通常为2-5）
       :return: 信道增益值
    """
    return rayleigh_distributed_small_scale_fading / np.power(distance, path_loss_exponent / 2)
    
def compute_channel_condition(
    channel_fading_gain: float,
    distance: float,
    path_loss_exponent: int,
) -> float:
    """
        计算信道条件（信道质量指标）
        说明：基于信道衰落增益和路径损耗的综合指标
        :param channel_fading_gain: 信道衰落增益
        :param distance: 传输距离（米）
        :param path_loss_exponent: 路径损耗指数
        :return: 信道条件值
    """
    return np.power(np.abs(channel_fading_gain), 2) * \
        1.0 / (np.power(distance, path_loss_exponent))

def compute_SINR(
    white_gaussian_noise: int,
    channel_condition: float,
    transmission_power: float,
    intra_edge_interference: float,
    inter_edge_interference: float
) -> float:
    """
        计算车辆传输的信号与干扰加噪声比（SINR）
        Args:
            white_gaussian_noise: 高斯白噪声功率（单位：dBm），例如-70 dBm
            channel_condition: 信道条件值
            transmission_power: 车辆发射功率（单位：mW），例如10 mW
            intra_edge_interference: 边缘节点内干扰功率（单位：W）
            inter_edge_interference: 边缘节点间干扰功率（单位：W）
        Returns:
            SINR值（无量纲）
        """
    # 信号功率 = 信道条件 × 发射功率（转换为瓦）
    # 噪声加干扰 = 高斯白噪声（转换为瓦） + 内干扰 + 外干扰
    """
    Compute the SINR of a vehicle transmission
    Args:
        white_gaussian_noise: the white gaussian noise of the channel, e.g., -70 dBm
        channel_fading_gain: the channel fading gain, e.g., Gaussion distribution with mean 2 and variance 0.4
        distance: the distance between the vehicle and the edge, e.g., 300 meters
        path_loss_exponent: the path loss exponent, e.g., 3
        transmission_power: the transmission power of the vehicle, e.g., 10 mW
    Returns:
        SNR: the SNR of the transmission
    """
    # print("cover_dBm_to_W(white_gaussian_noise): ", cover_dBm_to_W(white_gaussian_noise))
    # print("intra_edge_interference: ", intra_edge_interference)
    # print("inter_edge_interference: ", inter_edge_interference)
    # print("channel_condition: ", channel_condition)
    # print("cover_mW_to_W(transmission_power): ", cover_mW_to_W(transmission_power))
    # print("noise plus interference: ", (cover_dBm_to_W(white_gaussian_noise) + intra_edge_interference + inter_edge_interference))
    # print("signal: ", channel_condition * cover_mW_to_W(transmission_power))
    return (1.0 / (cover_dBm_to_W(white_gaussian_noise) + intra_edge_interference + inter_edge_interference)) * \
        np.power(np.absolute(channel_condition), 2) * cover_mW_to_W(transmission_power)

def compute_SNR(
    white_gaussian_noise: int,
    channel_condition: float,
    transmission_power: float,
    intra_edge_interference: float,
) -> float:
    """
        计算信噪比（SNR）
        说明：与SINR相比忽略了边缘节点间干扰
        :param white_gaussian_noise: 高斯白噪声功率（dBm）
        :param channel_condition: 信道条件值
        :param transmission_power: 发射功率（mW）
        :param intra_edge_interference: 边缘节点内干扰功率（W）
        :return: SNR值（无量纲）
    """
    return (1.0 / (cover_dBm_to_W(white_gaussian_noise) + intra_edge_interference)) * \
        channel_condition * cover_mW_to_W(transmission_power)

def compute_edge_reward_with_SNR(SNR, bandwidth: float, data_size: float) -> float:
    """
        基于SNR计算边缘节点的奖励值
        说明：结合带宽和数据量，反映传输效率
        :param SNR: 信噪比
        :param bandwidth: 带宽（单位：MHz）
        :param data_size: 数据量（单位：比特）
        :return: 奖励值
    """
    return data_size / cover_MHz_to_Hz(bandwidth) * np.log2(1 + SNR)

def compute_transmission_rate(SINR, bandwidth) -> float:
    """
       计算传输速率（单位：比特/秒）
       基于香农公式：速率 = 带宽 × log2(1 + SINR)
       :param SINR: 信号与干扰加噪声比
       :param bandwidth: 带宽（单位：MHz）
       :return: 传输速率（bit/s）
    """
    """
    :param SNR:
    :param bandwidth:
    :return: transmission rate measure by bit/s
    """
    return float(cover_MHz_to_Hz(bandwidth) * np.log2(1 + SINR))

def generate_channel_fading_gain(mean_channel_fading_gain, second_moment_channel_fading_gain, size: int = 1):
    """
       生成信道衰落增益（符合高斯分布）
       :param mean_channel_fading_gain: 均值
       :param second_moment_channel_fading_gain: 二阶矩（用于计算标准差）
       :param size: 生成的样本数量
       :return: 信道衰落增益数组
    """
    channel_fading_gain = np.random.normal(loc=mean_channel_fading_gain, scale=second_moment_channel_fading_gain, size=size)
    return channel_fading_gain

def cover_bps_to_Mbps(bps: float) -> float:
    """将比特每秒（bps）转换为兆比特每秒（Mbps）"""
    return bps / 1000000

def cover_Mbps_to_bps(Mbps: float) -> float:
    """将兆比特每秒（Mbps）转换为比特每秒（bps）"""
    return Mbps * 1000000

def cover_MHz_to_Hz(MHz: float) -> float:
    """将兆赫兹（MHz）转换为赫兹（Hz）"""
    return MHz * 1000000

def cover_ratio_to_dB(ratio: float) -> float:
    """将功率比转换为分贝（dB）"""
    return 10 * np.log10(ratio)

def cover_dB_to_ratio(dB: float) -> float:
    """将分贝（dB）转换为功率比"""
    return np.power(10, (dB / 10))

def cover_dBm_to_W(dBm: float) -> float:
    """将分贝毫瓦（dBm）转换为瓦（W）"""
    return np.power(10, (dBm / 10)) / 1000

def cover_W_to_dBm(W: float) -> float:
    """将瓦（W）转换为分贝毫瓦（dBm）"""
    return 10 * np.log10(W * 1000)

def cover_W_to_mW(W: float) -> float:
    """将瓦（W）转换为毫瓦（mW）"""
    return W * 1000

def cover_mW_to_W(mW: float) -> float:
    """将毫瓦（mW）转换为瓦（W）"""
    return mW / 1000

"""Generate a random following the Complex normal distribution, which follows the normal distribution with mean 0 and variance 1"""
def generate_complex_normal_distribution(size: int = 1):
    """
       生成复正态分布随机数（均值为0，方差为1）
       说明：实部和虚部分别服从标准正态分布
       :param size: 生成的样本数量
       :return: 复正态分布数组
    """
    return np.random.normal(loc=0, scale=1, size=size) + 1j * np.random.normal(loc=0, scale=1, size=size)

# def generate_complex_normal_distribution(mean: complex, covariance: np.matrix, size: int = 1):
#     return np.random.multivariate_normal(mean, covariance, size)

if __name__ == "__main__":
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 100, 3))
    
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 200, 3))
    
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 300, 3))
        
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 400, 3))
    
    
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 500, 3))

    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 1500, 3))
        
    for i in range(3):
        # print(generate_complex_normal_distribution())
        # print(type(generate_complex_normal_distribution()))
        
        print(compute_channel_gain(generate_complex_normal_distribution(), 2000, 3))
    
