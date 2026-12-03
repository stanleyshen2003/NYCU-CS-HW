#!/bin/bash

# 建立 capture 目錄
mkdir -p /capture

PCAP_FILE="/capture/mtls-handshake.pcap"

echo "Starting packet capture on eth0 (port 4433)..."
echo "PCAP file will be saved to: $PCAP_FILE"
echo ""

# 開始 tcpdump 並放到背景
sudo tcpdump -i eth0 -w "$PCAP_FILE" port 4433 &
TCPDUMP_PID=$!

sleep 1

echo "Executing successful mTLS connection (Scenario 1)..."
echo ""

# 執行成功的 mTLS 連線
curl -v --cacert /certs/rootCA.crt \
     --cert /certs/client.crt \
     --key /certs/client.key \
     https://server:4433/ 2>&1

sleep 2

# 停止 tcpdump
echo ""
echo "Stopping packet capture..."
kill $TCPDUMP_PID 2>/dev/null || true
sleep 1

echo "✓ Packet capture completed!"
echo "  File: $PCAP_FILE"
echo ""
echo "To view the capture file:"
echo "  wireshark /capture/mtls-handshake.pcap"
