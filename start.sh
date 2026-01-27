#!/bin/bash

if [ ! -f .env ]; then
    echo "[ERROR] .env file not found."
    exit 1
fi

export PYTHONPATH=$PYTHONPATH:$(pwd)
echo "[INFO] Starting Simple-RAG..."
python3 -m app.main 
