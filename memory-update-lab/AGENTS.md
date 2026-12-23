# 实验运行偏好

在远端 tmux 会话中启动实验，启动后把会话名、连接命令和日志位置发给用户。VSR 测评可用 `python -m evaluation.vsr_tmux --session <新会话名> --output <新目录> --gpus <空闲卡号>`，其中 `progress` 显示进度，`logs` 显示原始日志。
