import re
import matplotlib.pyplot as plt

def extract_losses(log_path):
    """从日志文件中提取loss序列"""
    losses = []
    with open(log_path, 'r') as f:
        for line in f:
            if 'loss:' in line:
                # 使用正则表达式提取所有数字（含小数）
                match = re.search(r'loss:\s*([\d\.e+-]+)', line)
                if match:
                    try:
                        loss = float(match.group(1))
                        losses.append(loss)
                    except ValueError:
                        continue
    losses = losses[::200]

    return losses

def plot_and_save(log_path1, log_path2, output_path):
    """绘制双loss曲线并保存"""
    plt.figure(figsize=(12, 6))
    
    # 提取两个日志的loss数据
    losses1 = extract_losses(log_path1)
    losses2 = extract_losses(log_path2)
    
    # 生成行号序列
    x1 = range(len(losses1))
    x2 = range(len(losses2))
    
    # 绘制曲线
    plt.plot(x1, losses1, 'b-', alpha=0.7, label='Model 1')
    plt.plot(x2, losses2, 'r--', alpha=0.7, label='Model 2')
    
    # 图表装饰
    plt.title('Training Loss Progression by Step')
    plt.xlabel('Training Step (Line Number)')
    plt.ylabel('Loss Value')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0,2)
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# 使用示例
plot_and_save(
    log_path1 = '/mnt/data/lcx/traveluav/uav_navigation-main/Model/LLaMA-UAV/scripts/llm/app.log',
    log_path2 = '/mnt/data/lcx/traveluav/TravelUAV/Model/LLaMA-UAV/scripts/llm/output.log',
    output_path = 'loss_curves.png'
)
