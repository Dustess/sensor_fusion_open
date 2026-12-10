#!/bin/bash
# KITTI原始数据下载脚本

RAW_DATA_DIR="/home/robot/KITTI/YOLO-LiDAR-Fusion/KITTI_raw_data"
BASE_URL="https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"

# 常用序列列表
SEQUENCES=(
    "2011_09_26_drive_0020"

)

mkdir -p "$RAW_DATA_DIR"
cd "$RAW_DATA_DIR"

echo "开始下载KITTI原始数据..."
echo "注意：如果下载失败，可能需要从官网手动下载："
echo "https://www.cvlibs.net/datasets/kitti/raw_data.php"
echo ""

for seq in "${SEQUENCES[@]}"; do
    echo "尝试下载序列: $seq"
    
    # 尝试不同的URL格式
    URLS=(
        "${BASE_URL}/${seq}/${seq}_sync.zip"
        "${BASE_URL}/${seq}_sync/${seq}_sync.zip"
        "${BASE_URL}/${seq}/${seq}.zip"
    )
    
    for url in "${URLS[@]}"; do
        if wget -c --spider "$url" 2>&1 | grep -q "200 OK"; then
            echo "找到有效链接: $url"
            wget -c --progress=bar:force "$url" -O "${seq}_sync.zip"
            if [ $? -eq 0 ]; then
                echo "✅ 成功下载: $seq"
                break
            fi
        fi
    done
    
    sleep 1
done

echo ""
echo "下载完成！如果某些序列下载失败，请从官网手动下载"
