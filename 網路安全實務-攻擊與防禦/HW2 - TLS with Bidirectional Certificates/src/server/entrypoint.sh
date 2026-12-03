#!/bin/bash

echo "Starting HTTP server on port 8000..."
python3 -m http.server 8000 &
HTTP_PID=$!

sleep 1
echo "HTTP server started (PID: $HTTP_PID)"

echo "Starting stunnel4 with mTLS proxy on port 4433..."
stunnel4 /config/stunnel.conf

# Wait for stunnel to keep running
wait $HTTP_PID
