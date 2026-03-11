import MDAnalysis as mda
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

def calculate_tetrahedral_order_parameter(oxygen_positions, box_dimensions):
    """
    计算一组氧原子位置的四面体序参数，处理坐标超出盒子边界的情况。
    """
    # 首先确保坐标在盒子范围内 [0, box_size)
    lx, ly, lz = box_dimensions[:3]
    
    # 将坐标包装到盒子内
    wrapped_positions = oxygen_positions.copy()
    wrapped_positions[:, 0] = wrapped_positions[:, 0] % lx
    wrapped_positions[:, 1] = wrapped_positions[:, 1] % ly
    wrapped_positions[:, 2] = wrapped_positions[:, 2] % lz
    
    # 使用cKDTree进行最近邻搜索，考虑周期性边界条件
    tree = cKDTree(wrapped_positions, boxsize=box_dimensions[:3])
    
    q_values = np.zeros(len(oxygen_positions))
    for i, pos in enumerate(wrapped_positions):
        # 查找每个氧原子最近的5个邻居（包括自身）
        distances, indices = tree.query(pos, k=5)
        
        # 跳过自身（索引0），获取最近4个邻居的索引
        neighbor_indices = indices[1:5]
        neighbor_positions = wrapped_positions[neighbor_indices]
        
        # 计算从中心原子到每个邻居原子的向量
        vectors = neighbor_positions - pos
        
        # 应用最小镜像约定，确保向量是最短的
        vectors = vectors - np.rint(vectors / box_dimensions[:3]) * box_dimensions[:3]
        
        # 归一化向量
        norm_vectors = vectors / np.linalg.norm(vectors, axis=1)[:, np.newaxis]
        
        # 计算所有邻居对之间的角度（点积）
        sum_angles = 0.0
        for j in range(4):
            for k in range(j+1, 4):
                dot_product = np.dot(norm_vectors[j], norm_vectors[k])
                # 防止浮点误差导致arccos定义域错误
                dot_product = np.clip(dot_product, -1.0, 1.0)
                angle = np.arccos(dot_product)
                sum_angles += (np.cos(angle) + 1/3)**2
                
        # 计算当前氧原子的序参数 q_i
        q_values[i] = 1 - (3/8) * sum_angles
        
    return q_values

def draw_distribution(data, bins=400, xmin=-0.2, xmax=1.0):
    """绘制分布图 - 增加bins数量使数据点更密"""
    hist, bin_edges = np.histogram(data, bins=bins, range=(xmin, xmax), density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, hist * 100  # 转换为百分比

def draw_distribution_kde(data, xmin=-0.2, xmax=1.0, n_points=500):
    """使用核密度估计绘制更平滑的分布图"""
    # 去除可能的NaN或无穷大值
    data = data[np.isfinite(data)]
    
    # 使用高斯核密度估计
    kde = gaussian_kde(data)
    
    # 生成更密集的x值点
    xdata = np.linspace(xmin, xmax, n_points)
    
    # 计算概率密度
    probability = kde(xdata) * 100  # 转换为百分比
    
    return xdata, probability

# 加载LAMMPS轨迹
# 请确保提供正确的拓扑文件（如LAMMPS data文件）和轨迹文件
u = mda.Universe('system.data', 'NVT_system.lammpstrj', format='LAMMPSDUMP')

# 选择水分子氧原子 - 根据你的体系修改选择语句
water_oxygens = u.select_atoms('type 4')  # 假设类型1是氧原子

print(f"找到 {len(water_oxygens)} 个水分子氧原子")

all_q_values = []  # 存储所有帧的序参数结果

# 遍历轨迹帧并计算序参数
for i, ts in enumerate(u.trajectory):
    if i % 100 == 0:
        print(f"正在分析第 {i} 帧")
    
    # 获取当前帧的氧原子位置
    current_positions = water_oxygens.positions
    
    # 获取当前帧的盒子尺寸
    current_box = ts.dimensions
    
    # 计算当前帧的四面体序参数
    try:
        q_frame = calculate_tetrahedral_order_parameter(current_positions, current_box)
        all_q_values.append(q_frame)
    except Exception as e:
        print(f"在第 {i} 帧计算序参数时出错: {e}")
        # 跳过这一帧
        continue

# 将结果转换为NumPy数组以便分析
all_q_values = np.concatenate(all_q_values)  # 将所有帧的结果合并为一维数组

# 结果分析与可视化
average_q = np.mean(all_q_values)
print(f"所有帧所有水分子的平均四面体序参数: {average_q:.4f}")

# 方法一：增加分箱数的直方图
xdata_hist, probability_hist = draw_distribution(all_q_values, bins=400)

# 方法二：KDE平滑曲线
xdata_kde, probability_kde = draw_distribution_kde(all_q_values, n_points=500)

# 保存两种方法的数据
# 直方图数据
hist_data = np.column_stack((xdata_hist, probability_hist))
np.savetxt('tetrahedral_order_histogram_400bins.txt', hist_data, 
           header='Bin_Center Probability(%)', fmt='%.6f')

# KDE平滑数据 - 这个文件数据点更密集，适合在Origin中使用
kde_data = np.column_stack((xdata_kde, probability_kde))
np.savetxt('tetrahedral_order_kde_smooth.txt', kde_data, 
           header='X_Value Probability(%)', fmt='%.6f')

# 绘制对比图
plt.figure(figsize=(12, 6))
plt.plot(xdata_hist, probability_hist, 'b-', linewidth=1, alpha=0.7, label='Histogram (400 bins)')
plt.plot(xdata_kde, probability_kde, 'r-', linewidth=2, label='KDE Smooth')
plt.xlabel('Tetrahedral Order Parameter (q)', fontsize=14)
plt.ylabel('Probability (%)', fontsize=14)
plt.title('Water Tetrahedral Order Parameter Distribution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('tetrahedral_order_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 保存原始数据到文件
np.savetxt('tetrahedral_order_parameters.txt', all_q_values)

print("分析完成！结果已保存到文件。")
print("使用 'tetrahedral_order_kde_smooth.txt' 在Origin中绘制，数据点更密集。")