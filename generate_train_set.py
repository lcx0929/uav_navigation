# import os
# import json
# import argparse
# from tqdm import tqdm

# def find_and_generate_json_entries(root_dir):
#     result = []
#     # 获取绝对路径以确保相对路径计算正确
#     abs_root = os.path.abspath(root_dir)
    
#     for root, dirs, files in tqdm(os.walk(abs_root)):
#         for file in files:
#             if file == "merged_data.json":
#                 file_path = os.path.join(root, file)
                
#                 try:
#                     # 读取JSON文件获取length
#                     with open(file_path, 'r', encoding='utf-8') as f:
#                         data = json.load(f)
#                         length = data.get('length', 0)
                    
#                     if length > 0:
#                         # 转换为相对路径并统一为斜杠格式
#                         relative_path = os.path.relpath(file_path, abs_root)
#                         relative_path = relative_path.replace(os.sep, '/')
                        
#                         # 生成所有frame条目
#                         result.extend([
#                             {
#                                 "json": relative_path,
#                                 "frame": frame
#                             } for frame in range(1, length + 1)
#                         ])
#                 except Exception as e:
#                     print(f"Error processing {file_path}: {str(e)}")
    
#     return result

# if __name__ == "__main__":
#     '''parser = argparse.ArgumentParser(description='Generate JSON entries for merged_data.json files')
#     parser.add_argument('root_dir', default='/media/lcx/新加卷/traveluav/dataset/dataset',help='Root directory to search')
#     parser.add_argument('-o', '--output', default='output.json', help='Output file name')
    
#     args = parser.parse_args()'''
    
#     entries = find_and_generate_json_entries('/media/lcx/新加卷/traveluav/dataset/dataset')
    
#     with open('output.json', 'w', encoding='utf-8') as f:
#         json.dump(entries, f, indent=4)
    
#     #print(f"Successfully generated {len(entries)} entries in {args.output}")


import os
import json
import math
import random
import argparse
from tqdm import tqdm
def find_and_generate_json_entries(root_dir):
    result = []
    abs_root = os.path.abspath(root_dir)
    
    # 收集所有包含目标文件的目录
    target_dirs = []
    for root, _, files in os.walk(abs_root):
        if 'merged_data.json' in files:
            target_dirs.append(root)
            print(root)
    
    # 计算抽样数量（至少1个）
    total = len(target_dirs)
    if total == 0:
        return []
    
    sample_size = math.ceil(total * 0.25)  # 向上取整
    sampled_dirs = random.sample(target_dirs, sample_size)
    
    # 处理抽样目录
    for dir_path in tqdm(sampled_dirs):
        file_path = os.path.join(dir_path, 'merged_data.json')
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                length = data.get('length', 0)
            
            if length > 0:
                # 转换路径格式
                relative_path = os.path.relpath(file_path, abs_root)
                relative_path = relative_path.replace(os.sep, '/')
                
                # 生成帧条目
                result.extend([
                    {
                        "json": relative_path,
                        "frame": frame
                    } for frame in range(1, length + 1)
                ])
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
    
    return result

if __name__ == "__main__":
    '''parser = argparse.ArgumentParser(description='Sampled JSON entries generator')
    parser.add_argument('root_dir', help='Root directory to search')
    parser.add_argument('-o', '--output', default='sampled_output.json', help='Output file name')
    
    args = parser.parse_args()'''
    
    entries = find_and_generate_json_entries('/media/ubuntu/data/lcx/dataset/traveluav_dataset')
    
    with open('spilt_dataset_0.25.json', 'w', encoding='utf-8') as f:
        json.dump(entries, f, indent=4)
    
    #print(f"Sampled {len(entries)} frames from {math.ceil(len(entries)/30)} files, saved to {args.output}")