#!/bin/bash
# Gemma 4 E4B 翻译服务管理脚本
# 用法: ./start_gemma_server.sh [start|stop|status|restart]

MODEL_PATH="/home/hawk/models/gemma-4-E4B-it-Q4_K_M.gguf"
SERVER_BIN="/home/hawk/llama.cpp/build/bin/llama-server"
TEMPLATE_FILE="/home/hawk/llama.cpp/models/templates/google-gemma-4-31B-it.jinja"
PORT=8080
HOST="127.0.0.1"
LOG_FILE="/home/hawk/bilibili-translator/gemma_server.log"
PID_FILE="/home/hawk/bilibili-translator/gemma_server.pid"

start_server() {
    if [ -f "$PID_FILE" ] && kill -0 $(cat "$PID_FILE") 2>/dev/null; then
        echo "⚠️  Gemma 服务已在运行 (PID: $(cat $PID_FILE))"
        return 1
    fi

    echo "🚀 启动 Gemma 4 E4B 翻译服务..."
    echo "   模型: $MODEL_PATH"
    echo "   端口: $PORT"

    nohup "$SERVER_BIN" \
        -m "$MODEL_PATH" \
        --host "$HOST" \
        --port "$PORT" \
        -ngl 99 \
        -c 4096 \
        --jinja \
        --chat-template-file "$TEMPLATE_FILE" \
        > "$LOG_FILE" 2>&1 &

    echo $! > "$PID_FILE"
    sleep 5

    if kill -0 $(cat "$PID_FILE") 2>/dev/null; then
        echo "✅ Gemma 服务已启动 (PID: $(cat $PID_FILE))"
        echo "   日志: $LOG_FILE"
    else
        echo "❌ 启动失败，查看日志: $LOG_FILE"
        tail -20 "$LOG_FILE"
        return 1
    fi
}

stop_server() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if kill -0 "$PID" 2>/dev/null; then
            echo "🛑 停止 Gemma 服务 (PID: $PID)..."
            kill "$PID"
            sleep 2
            if kill -0 "$PID" 2>/dev/null; then
                kill -9 "$PID"
            fi
            echo "✅ 已停止"
        else
            echo "⚠️  进程已不存在"
        fi
        rm -f "$PID_FILE"
    else
        echo "⚠️  未找到 PID 文件，尝试按进程名清理..."
        pkill -f "llama-server.*gemma-4" && echo "✅ 已清理" || echo "无运行中的服务"
    fi
}

status_server() {
    if [ -f "$PID_FILE" ] && kill -0 $(cat "$PID_FILE") 2>/dev/null; then
        echo "✅ Gemma 服务运行中 (PID: $(cat $PID_FILE))"
        curl -s "http://$HOST:$PORT/health" 2>/dev/null && echo ""
    else
        echo "⭕ Gemma 服务未运行"
    fi
}

case "${1:-status}" in
    start)   start_server ;;
    stop)    stop_server ;;
    restart) stop_server; sleep 1; start_server ;;
    status)  status_server ;;
    *)       echo "用法: $0 {start|stop|restart|status}" ;;
esac
