# NS2025 mTLS 作業實作指南

> 本指南採用 **Docker Compose** 環境，模擬獨立的 Client/Server 兩台機器。
> 完整實作約 30-40 分鐘，包括憑證生成、環境設置、測試驗證。

---

## 前置需求

```bash
# 確保已安裝
docker --version       # Docker Desktop 或 Docker Engine
docker compose version # Docker Compose V2+
openssl version        # 通常系統自帶
curl --version         # 通常系統自帶
```

---

## 目錄結構

```
~/NS2025/
├── ASSIGNMENT.md
├── IMPLEMENTATION.md          ← 你在這裡
├── README.md
├── docker-compose.yml
├── pki/
│   └── gen-certs.sh
├── server/
│   ├── Dockerfile
│   ├── stunnel.conf
│   └── entrypoint.sh
├── client/
│   ├── Dockerfile
│   └── test-all.sh
└── capture/
    └── capture.sh
```

---

## Part 1: PKI 憑證生成（30 pts）

### Step 1.1 建立目錄結構

```bash
cd ~/NS2025

# 建立所有子目錄
mkdir -p pki/certs server client capture

# 建立 pki/certs 用來存放所有憑證
chmod 700 pki/certs
```

### Step 1.2 生成憑證腳本

建立 `pki/gen-certs.sh`：

```bash
#!/bin/bash
set -e

CERT_DIR="pki/certs"
mkdir -p "$CERT_DIR"

echo "=== Generating Root CA ==="
# 生成 Root CA 私鑰（RSA 2048-bit）
openssl genrsa -out "$CERT_DIR/rootCA.key" 2048

# 生成 Root CA 自簽憑證（有效期 10 年）
openssl req -new -x509 -days 3650 -key "$CERT_DIR/rootCA.key" \
  -out "$CERT_DIR/rootCA.crt" \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=Root-CA-NS2025"

echo "✓ Root CA 生成完成"
echo "  - rootCA.key (private key)"
echo "  - rootCA.crt (self-signed certificate)"

echo ""
echo "=== Generating Server Certificate ==="

# 生成 Server 私鑰
openssl genrsa -out "$CERT_DIR/server.key" 2048

# 生成 Server CSR (Certificate Signing Request)
openssl req -new -key "$CERT_DIR/server.key" \
  -out "$CERT_DIR/server.csr" \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=server"

# 用 Root CA 簽署 Server 憑證（有效期 1 年）
openssl x509 -req -days 365 \
  -in "$CERT_DIR/server.csr" \
  -CA "$CERT_DIR/rootCA.crt" \
  -CAkey "$CERT_DIR/rootCA.key" \
  -CAcreateserial \
  -out "$CERT_DIR/server.crt"

echo "✓ Server 憑證生成完成"
echo "  - server.key (private key)"
echo "  - server.csr (certificate signing request)"
echo "  - server.crt (signed certificate by Root CA)"

echo ""
echo "=== Generating Client Certificate ==="

# 生成 Client 私鑰
openssl genrsa -out "$CERT_DIR/client.key" 2048

# 生成 Client CSR
openssl req -new -key "$CERT_DIR/client.key" \
  -out "$CERT_DIR/client.csr" \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=client"

# 用 Root CA 簽署 Client 憑證（有效期 1 年）
openssl x509 -req -days 365 \
  -in "$CERT_DIR/client.csr" \
  -CA "$CERT_DIR/rootCA.crt" \
  -CAkey "$CERT_DIR/rootCA.key" \
  -CAcreateserial \
  -out "$CERT_DIR/client.crt"

echo "✓ Client 憑證生成完成"
echo "  - client.key (private key)"
echo "  - client.csr (certificate signing request)"
echo "  - client.crt (signed certificate by Root CA)"

echo ""
echo "=== Generating Fake CA (for failure testing) ==="

# 生成 Fake CA（用於 Failure 2 測試）
openssl genrsa -out "$CERT_DIR/fake-ca.key" 2048
openssl req -new -x509 -days 3650 -key "$CERT_DIR/fake-ca.key" \
  -out "$CERT_DIR/fake-ca.crt" \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=FakeOrg/CN=Fake-CA"

# 生成 Fake Client 憑證（由 Fake CA 簽署）
openssl genrsa -out "$CERT_DIR/fake-client.key" 2048
openssl req -new -key "$CERT_DIR/fake-client.key" \
  -out "$CERT_DIR/fake-client.csr" \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=FakeOrg/CN=fake-client"

openssl x509 -req -days 365 \
  -in "$CERT_DIR/fake-client.csr" \
  -CA "$CERT_DIR/fake-ca.crt" \
  -CAkey "$CERT_DIR/fake-ca.key" \
  -CAcreateserial \
  -out "$CERT_DIR/fake-client.crt"

echo "✓ Fake CA 和 Fake Client 憑證生成完成"
echo "  - fake-ca.key / fake-ca.crt"
echo "  - fake-client.key / fake-client.crt"

echo ""
echo "=== Certificate Summary ==="
ls -lh "$CERT_DIR"

echo ""
echo "=== Verification ==="
echo "✓ 驗證 Root CA:"
openssl x509 -in "$CERT_DIR/rootCA.crt" -text -noout | grep -A2 "Subject:"

echo "✓ 驗證 Server Certificate 簽署者:"
openssl x509 -in "$CERT_DIR/server.crt" -text -noout | grep -A2 "Issuer:"

echo "✓ 驗證 Client Certificate 簽署者:"
openssl x509 -in "$CERT_DIR/client.crt" -text -noout | grep -A2 "Issuer:"

echo ""
echo "✅ 所有憑證生成完成！"
```

### Step 1.3 執行憑證生成

```bash
# 賦予執行權限
chmod +x pki/gen-certs.sh

# 執行腳本
bash pki/gen-certs.sh
```

**預期輸出：**
```
=== Generating Root CA ===
✓ Root CA 生成完成
...
✅ 所有憑證生成完成！
```

**驗證憑證已生成：**
```bash
ls -lh pki/certs/
# 應該看到 10 個檔案：
# rootCA.key, rootCA.crt, rootCA.srl
# server.key, server.csr, server.crt
# client.key, client.csr, client.crt
# fake-ca.key, fake-ca.crt, fake-ca.srl
# fake-client.key, fake-client.csr, fake-client.crt
```

---

## Part 2: 服務配置（20 pts）

### Step 2.1 建立 stunnel.conf

建立 `server/stunnel.conf`：

```ini
# stunnel configuration for mTLS proxy
# Listens on port 4433, forwards to HTTP server on port 8000
# Requires client certificate verification

[https]
# mTLS proxy 監聽的連接埠
accept  = 0.0.0.0:4433

# 轉發目標（後端 HTTP server）
connect = 127.0.0.1:8000

# Server 憑證和私鑰
cert    = /certs/server.crt
key     = /certs/server.key

# Root CA 憑證用來驗證 Client
CAfile  = /certs/rootCA.crt

# 驗證級別：
# 0 = 不驗證
# 1 = 驗證但非必要
# 2 = 強制驗證（Client 必須提供有效憑證）
verify  = 2

# 其他建議設定
TIMEOUTclose = 0
```

### Step 2.2 建立 Server Dockerfile

建立 `server/Dockerfile`：

```dockerfile
FROM ubuntu:24.04

# 更新套件清單
RUN apt-get update && apt-get install -y \
    stunnel4 \
    python3 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 複製憑證
COPY pki/certs /certs

# 複製設定檔
COPY server/stunnel.conf /config/stunnel.conf
COPY server/entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh

WORKDIR /app
EXPOSE 4433 8000

ENTRYPOINT ["/entrypoint.sh"]
```

### Step 2.3 建立 Server entrypoint.sh

建立 `server/entrypoint.sh`：

```bash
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
```

```bash
chmod +x server/entrypoint.sh
```

---

## Part 3: 連線測試（30 pts）

### Step 3.1 建立 Client Dockerfile

建立 `client/Dockerfile`：

```dockerfile
FROM ubuntu:24.04

# 安裝需要的工具
RUN apt-get update && apt-get install -y \
    curl \
    tcpdump \
    net-tools \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 複製憑證和測試腳本
COPY pki/certs /certs
COPY client/test-all.sh /scripts/test-all.sh
COPY capture/capture.sh /scripts/capture.sh

RUN chmod +x /scripts/*.sh

WORKDIR /app
ENTRYPOINT ["/bin/bash"]
```

### Step 3.2 建立測試腳本

建立 `client/test-all.sh`：

```bash
#!/bin/bash

# Colors for output
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

SERVER_URL="https://server:4433/"

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}mTLS Connection Testing${NC}"
echo -e "${YELLOW}========================================${NC}"
echo ""

# ============================================
# Scenario 1: Success - Valid Certificate
# ============================================
echo -e "${GREEN}[Scenario 1] SUCCESS - Valid Client Certificate${NC}"
echo "Command:"
echo "curl -v --cacert /certs/rootCA.crt --cert /certs/client.crt --key /certs/client.key $SERVER_URL"
echo ""

curl -v --cacert /certs/rootCA.crt \
     --cert /certs/client.crt \
     --key /certs/client.key \
     $SERVER_URL

echo ""
echo -e "${GREEN}✓ Expected: HTTP 200 OK${NC}"
echo ""

# ============================================
# Scenario 2: Failure 1 - Missing Client Cert
# ============================================
echo -e "${RED}[Scenario 2] FAILURE 1 - No Client Certificate${NC}"
echo "Command:"
echo "curl -v --cacert /certs/rootCA.crt $SERVER_URL"
echo ""

curl -v --cacert /certs/rootCA.crt $SERVER_URL 2>&1 || true

echo ""
echo -e "${RED}✓ Expected: TLS alert / handshake failure${NC}"
echo ""

# ============================================
# Scenario 3: Failure 2 - Invalid CA
# ============================================
echo -e "${RED}[Scenario 3] FAILURE 2 - Untrusted Client Certificate${NC}"
echo "Command:"
echo "curl -v --cacert /certs/rootCA.crt --cert /certs/fake-client.crt --key /certs/fake-client.key $SERVER_URL"
echo ""

curl -v --cacert /certs/rootCA.crt \
     --cert /certs/fake-client.crt \
     --key /certs/fake-client.key \
     $SERVER_URL 2>&1 || true

echo ""
echo -e "${RED}✓ Expected: Certificate verification failed / connection rejected${NC}"
echo ""

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}All tests completed!${NC}"
echo -e "${YELLOW}========================================${NC}"
```

```bash
chmod +x client/test-all.sh
```

---

## Part 4: 封包分析（20 pts）

### Step 4.1 建立 tcpdump 腳本

建立 `capture/capture.sh`：

```bash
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
```

---

## 完整實作流程

### Step 1: 初始化環境

```bash
cd ~/NS2025

# 建立目錄
mkdir -p pki/certs server client capture

# 生成憑證
bash pki/gen-certs.sh
```

### Step 2: 建立所有配置文件

```bash
# 已在上方說明，複製所有檔案內容到對應位置
# - server/stunnel.conf
# - server/Dockerfile
# - server/entrypoint.sh
# - client/Dockerfile
# - client/test-all.sh
# - capture/capture.sh
```

### Step 3: 建立 docker-compose.yml

建立 `docker-compose.yml`：

```yaml
version: '3.8'

services:
  server:
    build:
      context: .
      dockerfile: server/Dockerfile
    container_name: mtls-server
    ports:
      - "4433:4433"
      - "8000:8000"
    networks:
      - mtls-net
    volumes:
      - ./pki/certs:/certs:ro
      - ./server:/config:ro
    stdin_open: true
    tty: true

  client:
    build:
      context: .
      dockerfile: client/Dockerfile
    container_name: mtls-client
    networks:
      - mtls-net
    volumes:
      - ./pki/certs:/certs:ro
      - ./client:/scripts:ro
      - ./capture:/capture:rw
    depends_on:
      - server
    stdin_open: true
    tty: true

networks:
  mtls-net:
    driver: bridge
```

### Step 4: 啟動環境

```bash
# 建立並啟動 containers
docker compose up -d

# 確認 server 啟動
docker compose logs server

# 確認 client 準備完成
docker compose logs client
```

### Step 5: 執行測試（截圖用）

```bash
# 進入 client container
docker compose exec client bash

# 執行測試
bash /scripts/test-all.sh

# 或逐個執行場景...
```

### Step 6: 封包擷取

```bash
# 進入 client container
docker compose exec client bash

# 執行 tcpdump（需要 sudo 權限或在 container 內 root）
bash /scripts/capture.sh
```

### Step 7: 清理環境

```bash
docker compose down
```

---

## Troubleshooting

### Issue: stunnel4 連接失敗

**症狀：** `curl: (60) SSL: CERTIFICATE_VERIFY_FAILED`

**解決：**
```bash
# 確認憑證路徑正確
ls -la pki/certs/

# 檢查 stunnel.conf 裡的路徑是否正確
cat server/stunnel.conf
```

### Issue: Server container 無法啟動

**症狀：** `stunnel4: FATAL: (...) No such file or directory`

**解決：**
```bash
# 重建 image 並清除快取
docker compose build --no-cache

# 檢查檔案複製是否成功
docker compose exec server ls -la /certs/
docker compose exec server cat /config/stunnel.conf
```

### Issue: Client 連線逾時

**症狀：** `curl: (28) Connection timed out`

**解決：**
```bash
# 確認 server 是否真的啟動
docker compose logs server

# 測試網路連通性
docker compose exec client ping server

# 確認 port 4433 開放
docker compose exec server netstat -tulpn | grep 4433
```

---

## 報告清單

交報告前，確認有以下內容：

- [ ] **Part 1 (30 pts):** 所有 openssl 命令列表（含輸出）
- [ ] **Part 2 (20 pts):** `stunnel.conf` 完整內容
- [ ] **Part 3 (30 pts):** 三個 curl 場景的截圖
  - [ ] Scenario 1: 成功 (HTTP 200)
  - [ ] Scenario 2: 失敗 (無 client cert)
  - [ ] Scenario 3: 失敗 (假憑證)
- [ ] **Part 4 (20 pts):** Wireshark/tcpdump 截圖

---

## 快速參考

```bash
# 一鍵初始化
bash pki/gen-certs.sh

# 一鍵啟動
docker compose up -d

# 執行測試
docker compose exec client bash /scripts/test-all.sh

# 查看日誌
docker compose logs -f server
docker compose logs -f client

# 清理
docker compose down
```

---

## 完成！🎉

接下來就是截圖和寫報告了。祝好運！
