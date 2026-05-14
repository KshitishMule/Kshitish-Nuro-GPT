#!/bin/bash
# NURO Online Edition - Startup Script

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== NURO Online Agent ==="
echo "Starting backend server..."
python3 backend.py &
BACKEND_PID=$!

# Wait for backend to be ready
sleep 2
echo "Backend started (PID: $BACKEND_PID)"

echo "Starting agent..."
python3 agent.py

# Cleanup backend on exit
kill $BACKEND_PID 2>/dev/null
