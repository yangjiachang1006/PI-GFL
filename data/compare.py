#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件夹比较脚本
比较两个文件夹中的文件名相同的文件数量和总文件数量
"""

import os
import sys
from pathlib import Path


def get_files_in_directory(directory_path, recursive=False):
    """
    获取目录中所有文件的名称集合

    Args:
        directory_path (str): 目录路径
        recursive (bool): 是否递归搜索子目录

    Returns:
        set: 文件名集合
        dict: 文件名到完整路径的映射
    """
    files_set = set()
    file_paths = {}

    try:
        if recursive:
            # 递归遍历所有子目录
            for root, dirs, files in os.walk(directory_path):
                for file in files:
                    files_set.add(file)
                    full_path = os.path.join(root, file)
                    if file in file_paths:
                        # 如果有重名文件，保存为列表
                        if not isinstance(file_paths[file], list):
                            file_paths[file] = [file_paths[file]]
                        file_paths[file].append(full_path)
                    else:
                        file_paths[file] = full_path
        else:
            # 只遍历当前目录
            for item in os.listdir(directory_path):
                item_path = os.path.join(directory_path, item)
                if os.path.isfile(item_path):
                    files_set.add(item)
                    file_paths[item] = item_path

    except (OSError, PermissionError) as e:
        print(f"读取目录 '{directory_path}' 时出错: {e}")
        return set(), {}

    return files_set, file_paths


def compare_directories(dir1_path, dir2_path, recursive=False, show_details=True):
    """
    比较两个目录

    Args:
        dir1_path (str): 第一个目录路径
        dir2_path (str): 第二个目录路径
        recursive (bool): 是否递归比较子目录
        show_details (bool): 是否显示详细信息

    Returns:
        dict: 比较结果统计
    """
    # 检查目录是否存在
    if not os.path.exists(dir1_path):
        print(f"错误：目录 '{dir1_path}' 不存在")
        return None

    if not os.path.exists(dir2_path):
        print(f"错误：目录 '{dir2_path}' 不存在")
        return None

    if not os.path.isdir(dir1_path):
        print(f"错误：'{dir1_path}' 不是一个目录")
        return None

    if not os.path.isdir(dir2_path):
        print(f"错误：'{dir2_path}' 不是一个目录")
        return None

    print(f"正在比较目录...")
    print(f"目录1: {os.path.abspath(dir1_path)}")
    print(f"目录2: {os.path.abspath(dir2_path)}")
    print(f"递归模式: {'是' if recursive else '否'}")
    print("=" * 80)

    # 获取两个目录的文件列表
    files1, paths1 = get_files_in_directory(dir1_path, recursive)
    files2, paths2 = get_files_in_directory(dir2_path, recursive)

    # 计算统计信息
    common_files = files1.intersection(files2)  # 相同文件名
    only_in_dir1 = files1 - files2  # 只在目录1中的文件
    only_in_dir2 = files2 - files1  # 只在目录2中的文件

    # 统计结果
    stats = {
        'dir1_total': len(files1),
        'dir2_total': len(files2),
        'common_count': len(common_files),
        'only_in_dir1': len(only_in_dir1),
        'only_in_dir2': len(only_in_dir2),
        'total_unique': len(files1.union(files2))
    }

    # 显示统计结果
    print("📊 统计结果:")
    print(f"  目录1总文件数: {stats['dir1_total']}")
    print(f"  目录2总文件数: {stats['dir2_total']}")
    print(f"  相同文件名数量: {stats['common_count']}")
    print(f"  仅在目录1中: {stats['only_in_dir1']}")
    print(f"  仅在目录2中: {stats['only_in_dir2']}")
    print(f"  总唯一文件名: {stats['total_unique']}")

    # 计算相似度百分比
    if stats['total_unique'] > 0:
        similarity = (stats['common_count'] / stats['total_unique']) * 100
        print(f"  文件名相似度: {similarity:.1f}%")

    if show_details and (stats['common_count'] > 0 or stats['only_in_dir1'] > 0 or stats['only_in_dir2'] > 0):
        print("\n" + "=" * 80)

        # 显示相同的文件名
        if common_files:
            print(f"\n✅ 相同的文件名 ({len(common_files)} 个):")
            for i, filename in enumerate(sorted(common_files), 1):
                print(f"  {i:3d}. {filename}")
                if i >= 10 and len(common_files) > 10:
                    print(f"      ... 还有 {len(common_files) - 10} 个文件")
                    break

        # 显示仅在目录1中的文件
        if only_in_dir1:
            print(f"\n📁 仅在目录1中的文件 ({len(only_in_dir1)} 个):")
            for i, filename in enumerate(sorted(only_in_dir1), 1):
                print(f"  {i:3d}. {filename}")
                if i >= 10 and len(only_in_dir1) > 10:
                    print(f"      ... 还有 {len(only_in_dir1) - 10} 个文件")
                    break

        # 显示仅在目录2中的文件
        if only_in_dir2:
            print(f"\n📁 仅在目录2中的文件 ({len(only_in_dir2)} 个):")
            for i, filename in enumerate(sorted(only_in_dir2), 1):
                print(f"  {i:3d}. {filename}")
                if i >= 10 and len(only_in_dir2) > 10:
                    print(f"      ... 还有 {len(only_in_dir2) - 10} 个文件")
                    break

    return stats


def export_results_to_file(stats, common_files, only_in_dir1, only_in_dir2,
                           dir1_path, dir2_path, output_file="comparison_result.txt"):
    """
    将比较结果导出到文件
    """
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("文件夹比较结果报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"目录1: {os.path.abspath(dir1_path)}\n")
            f.write(f"目录2: {os.path.abspath(dir2_path)}\n\n")

            f.write("统计结果:\n")
            f.write(f"  目录1总文件数: {stats['dir1_total']}\n")
            f.write(f"  目录2总文件数: {stats['dir2_total']}\n")
            f.write(f"  相同文件名数量: {stats['common_count']}\n")
            f.write(f"  仅在目录1中: {stats['only_in_dir1']}\n")
            f.write(f"  仅在目录2中: {stats['only_in_dir2']}\n")
            f.write(f"  总唯一文件名: {stats['total_unique']}\n\n")

            if stats['total_unique'] > 0:
                similarity = (stats['common_count'] / stats['total_unique']) * 100
                f.write(f"  文件名相似度: {similarity:.1f}%\n\n")

            if common_files:
                f.write(f"相同的文件名 ({len(common_files)} 个):\n")
                for i, filename in enumerate(sorted(common_files), 1):
                    f.write(f"  {i:3d}. {filename}\n")
                f.write("\n")

            if only_in_dir1:
                f.write(f"仅在目录1中的文件 ({len(only_in_dir1)} 个):\n")
                for i, filename in enumerate(sorted(only_in_dir1), 1):
                    f.write(f"  {i:3d}. {filename}\n")
                f.write("\n")

            if only_in_dir2:
                f.write(f"仅在目录2中的文件 ({len(only_in_dir2)} 个):\n")
                for i, filename in enumerate(sorted(only_in_dir2), 1):
                    f.write(f"  {i:3d}. {filename}\n")

        print(f"\n📄 详细结果已保存到: {output_file}")
        return True
    except Exception as e:
        print(f"保存结果文件时出错: {e}")
        return False


def main():
    """主函数"""
    print("文件夹比较工具")
    print("=" * 50)

    # 获取用户输入
    dir1 = input("请输入第一个文件夹路径: ").strip().strip('"\'')
    if not dir1:
        print("错误：必须提供第一个文件夹路径")
        return

    dir2 = input("请输入第二个文件夹路径: ").strip().strip('"\'')
    if not dir2:
        print("错误：必须提供第二个文件夹路径")
        return

    # 询问是否递归比较
    recursive_input = input("是否递归比较子文件夹？(y/N): ").strip().lower()
    recursive = recursive_input in ['y', 'yes', '是']

    # 询问是否显示详细信息
    details_input = input("是否显示详细的文件列表？(Y/n): ").strip().lower()
    show_details = details_input not in ['n', 'no', '否']

    print("\n" + "=" * 80)

    # 执行比较
    stats = compare_directories(dir1, dir2, recursive, show_details)

    if stats is None:
        return

    # 询问是否导出结果
    export_input = input("\n是否将详细结果导出到文件？(y/N): ").strip().lower()
    if export_input in ['y', 'yes', '是']:
        # 重新获取详细数据用于导出
        files1, _ = get_files_in_directory(dir1, recursive)
        files2, _ = get_files_in_directory(dir2, recursive)
        common_files = files1.intersection(files2)
        only_in_dir1 = files1 - files2
        only_in_dir2 = files2 - files1

        export_results_to_file(stats, common_files, only_in_dir1, only_in_dir2, dir1, dir2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n操作已被用户中断")
    except Exception as e:
        print(f"\n发生错误：{e}")
        import traceback

        traceback.print_exc()