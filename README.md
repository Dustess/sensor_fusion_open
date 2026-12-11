# sensor_fusion
code of sensor fusion
下载代码后：
每一个代码包是一个单独的小项目
例如第一个包：
进入与src同级的目录

```cpp
mkdir build
cd build
cmake ..
make 
./project_lidar_to_camera 
./show_lidar_top_view 




cd ~/sensor_fusion_open

# 1. 建议先加 .gitignore
cat > .gitignore <<'EOF'
.vscode/
.agent-cache/
**/.vs/
__pycache__/
*.pyc
build/
devel/
EOF

# 2. 建一个没有父提交的新分支 main
git checkout --orphan main
git add -A
git commit -m "Initial commit: LiDAR-camera fusion project"

# 3. 把 remote 指到新仓库
git remote set-url origin https://github.com/Dustess/sensor_fusion_open.git

# 4. 推送
git push -u origin main



cd ~/sensor_fusion_open

# 1. 查看新增/修改了哪些文件
git status

# 2. 把整个工程的变化都加入暂存区
git add -A

# 3. 提交一个新版本
git commit -m "更新：新增 xxx 功能/文件"

# 4. 推送到 GitHub
git push
git add -A 会包含：

新增文件
修改文件
删除文件
提交前建议检查
git status --short      # 看具体哪些文件
git diff --stat         # 看修改规模
如果发现不想上传的文件（构建产物、数据、缓存），先写进 .gitignore，再 git add -A。

常见情况
新文件没被加上？ 可能被 .gitignore 忽略了。确认后强制添加：

git add -f 路径/文件
push 被拒绝（remote 有新提交）？

git pull --rebase origin main
git push
想给版本打标签：

git tag v1.1
git push origin v1.1
