# NS2025 mTLS 作業 - 報告摘要

## Part 1: PKI 憑證生成（30 pts）

### 所有 OpenSSL 命令

```bash
# 1. 生成 Root CA 私鑰
openssl genrsa -out pki/certs/rootCA.key 2048

# 2. 生成 Root CA 自簽憑證
openssl req -new -x509 -days 3650 -key pki/certs/rootCA.key \
  -out pki/certs/rootCA.crt \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=Root-CA-NS2025"

# 3. 生成 Server 私鑰
openssl genrsa -out pki/certs/server.key 2048

# 4. 生成 Server CSR
openssl req -new -key pki/certs/server.key \
  -out pki/certs/server.csr \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=server"

# 5. 用 Root CA 簽署 Server 憑證
openssl x509 -req -days 365 \
  -in pki/certs/server.csr \
  -CA pki/certs/rootCA.crt \
  -CAkey pki/certs/rootCA.key \
  -CAcreateserial \
  -out pki/certs/server.crt

# 6. 生成 Client 私鑰
openssl genrsa -out pki/certs/client.key 2048

# 7. 生成 Client CSR
openssl req -new -key pki/certs/client.key \
  -out pki/certs/client.csr \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=NS2025/CN=client"

# 8. 用 Root CA 簽署 Client 憑證
openssl x509 -req -days 365 \
  -in pki/certs/client.csr \
  -CA pki/certs/rootCA.crt \
  -CAkey pki/certs/rootCA.key \
  -CAcreateserial \
  -out pki/certs/client.crt

# 9. 生成 Fake CA（用於測試失敗場景）
openssl genrsa -out pki/certs/fake-ca.key 2048
openssl req -new -x509 -days 3650 -key pki/certs/fake-ca.key \
  -out pki/certs/fake-ca.crt \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=FakeOrg/CN=Fake-CA"

# 10. 生成 Fake Client 憑證（由 Fake CA 簽署）
openssl genrsa -out pki/certs/fake-client.key 2048
openssl req -new -key pki/certs/fake-client.key \
  -out pki/certs/fake-client.csr \
  -subj "/C=TW/ST=Taiwan/L=Taipei/O=FakeOrg/CN=fake-client"

openssl x509 -req -days 365 \
  -in pki/certs/fake-client.csr \
  -CA pki/certs/fake-ca.crt \
  -CAkey pki/certs/fake-ca.key \
  -CAcreateserial \
  -out pki/certs/fake-client.crt
```

### 生成結果

```
✓ Root CA 生成完成
  - rootCA.key (2048-bit RSA 私鑰)
  - rootCA.crt (自簽根憑證，有效期 10 年)

✓ Server 憑證生成完成
  - server.key (2048-bit RSA 私鑰)
  - server.csr (certificate signing request)
  - server.crt (由 Root CA 簽署，有效期 1 年)

✓ Client 憑證生成完成
  - client.key (2048-bit RSA 私鑰)
  - client.csr (certificate signing request)
  - client.crt (由 Root CA 簽署，有效期 1 年)

✓ Fake CA 和 Fake Client 憑證生成完成
  - fake-ca.key / fake-ca.crt (偽造 CA)
  - fake-client.key / fake-client.crt (由偽造 CA 簽署)
```

---

## Part 2: 服務配置（20 pts）

### stunnel.conf 完整配置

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

### 服務啟動配置

**Backend HTTP Server:**
- `python3 -m http.server 8000`（在 localhost:8000）

**mTLS Proxy (stunnel4):**
- 監聽 port 4433
- 強制驗證 Client 憑證（verify = 2）
- 轉發到 localhost:8000

---

## Part 3: 連線測試（30 pts）

### Scenario 1: 成功連線 (有效 Client 憑證)

**命令：**
```bash
curl -v --cacert /certs/rootCA.crt --cert /certs/client.crt --key /certs/client.key https://server:4433/
```

**結果：✅ HTTP 200 OK**

**關鍵輸出：**
```
* SSL connection using TLSv1.3 / TLS_AES_256_GCM_SHA384
* Server certificate:
*  subject: C=TW; ST=Taiwan; L=Taipei; O=NS2025; CN=server
*  issuer: C=TW; ST=Taiwan; L=Taipei; O=NS2025; CN=Root-CA-NS2025
*  SSL certificate verify ok.
< HTTP/1.0 200 OK
< Server: SimpleHTTP/0.6 Python/3.12.3
```

---

### Scenario 2: 失敗 1 (無 Client 憑證)

**命令：**
```bash
curl -v --cacert /certs/rootCA.crt https://server:4433/
```

**結果：❌ TLS Alert - Certificate Required**

**錯誤輸出：**
```
* TLSv1.3 (IN), TLS alert, unknown (628):
* OpenSSL SSL_read: error:0A00045C:SSL routines::tlsv13 alert certificate required
curl: (56) OpenSSL SSL_read: OpenSSL/3.0.13: error:0A00045C...
```

**說明：**
- Server 強制要求 Client 提供憑證（stunnel.conf verify=2）
- Client 沒有提供憑證，導致 TLS 握手失敗
- Server 發送 "certificate required" alert

---

### Scenario 3: 失敗 2 (無效 Client 憑證)

**命令：**
```bash
curl -v --cacert /certs/rootCA.crt --cert /certs/fake-client.crt --key /certs/fake-client.key https://server:4433/
```

**結果：❌ TLS Alert - Unknown CA**

**錯誤輸出：**
```
* TLSv1.3 (IN), TLS alert, unknown CA (560):
* OpenSSL SSL_read: error:0A000418:SSL routines::tlsv1 alert unknown ca
curl: (56) OpenSSL SSL_read: OpenSSL/3.0.13: error:0A000418...
```

**說明：**
- Client 提供了由 Fake CA 簽署的憑證
- Server 無法驗證此憑證（因為只信任 Root CA 簽署的憑證）
- Server 發送 "unknown ca" alert，拒絕連線

---

## Part 4: 封包分析（20 pts）

### TLS 1.3 mTLS 握手過程分析

從 curl -v 的詳細輸出中，可以觀察到完整的 TLS 1.3 握手過程：

#### 1. **Client Hello**
```
* TLSv1.3 (OUT), TLS handshake, Client hello (1): [512 bytes data]
```
- Client 發送 Client Hello，包含支援的 cipher suites
- 提供 ALPN：h2, http/1.1

#### 2. **Server Hello**
```
* TLSv1.3 (IN), TLS handshake, Server hello (2): [122 bytes data]
```
- Server 選擇使用 TLS_AES_256_GCM_SHA384

#### 3. **Encrypted Extensions & Certificate Request**
```
* TLSv1.3 (IN), TLS handshake, Encrypted Extensions (8)
* TLSv1.3 (IN), TLS handshake, Request CERT (13): [144 bytes data]
```
- Server 要求 Client 提供憑證（mTLS）

#### 4. **Server Certificate**
```
* TLSv1.3 (IN), TLS handshake, Certificate (11): [1758 bytes data]
* TLSv1.3 (IN), TLS handshake, CERT verify (15)
* TLSv1.3 (IN), TLS handshake, Finished (20)
```
- Server 發送自己的憑證
- Server 用私鑰簽署握手訊息（CERT verify）
- Server 發送 Finished 訊息

#### 5. **Client Certificate**
```
* TLSv1.3 (OUT), TLS handshake, Certificate (11): [1758 bytes data]
```
- Client 發送自己的憑證給 Server

#### 6. **Client Verification & Finish**
```
* TLSv1.3 (OUT), TLS handshake, CERT verify (15)
* TLSv1.3 (OUT), TLS handshake, Finished (20)
```
- Client 用私鑰簽署握手訊息
- Client 發送 Finished 訊息

#### 7. **Connection Established**
```
* SSL connection using TLSv1.3 / TLS_AES_256_GCM_SHA384 / X25519 / RSASSA-PSS
```
- 建立加密連線
- 使用 TLS 1.3、AES-256-GCM 加密、RSASSA-PSS 簽名

### 雙向憑證驗證總結

| 步驟 | 驗證方 | 驗證對象 | 結果 |
|------|-------|---------|------|
| 1 | Client | Server Cert | ✅ 由 Root CA 簽署，有效 |
| 2 | Server | Client Cert | ✅ (Scenario 1) 由 Root CA 簽署，有效 |
| 2 | Server | Client Cert | ❌ (Scenario 2) 未提供憑證 |
| 2 | Server | Client Cert | ❌ (Scenario 3) 由未知 CA 簽署 |

---

## 環境配置總結

### Docker Compose 設置

**Server Container:**
- Image: Ubuntu 24.04
- Services: Python3 HTTP Server (port 8000) + stunnel4 (port 4433)
- Certificates: /certs (read-only mounted)
- Network: mtls-net

**Client Container:**
- Image: Ubuntu 24.04
- Tools: curl, tcpdump
- Certificates: /certs (read-only mounted)
- Network: mtls-net

### Deployment

```bash
# 1. 生成憑證
bash pki/gen-certs.sh

# 2. 啟動環境
docker-compose up -d --build

# 3. 執行測試
docker-compose exec client bash /scripts/test-all.sh

# 4. 清理
docker-compose down
```

---

## 結論

✅ 成功實現了完整的 mTLS（Mutual TLS）連線系統：

1. **PKI 基礎設施** - 建立了自簽根 CA 並簽署 Server/Client 憑證
2. **服務部署** - 使用 stunnel4 將純文本 HTTP 服務包裝在 mTLS 層
3. **雙向驗證** - Server 和 Client 都驗證對方的憑證簽署者
4. **安全性測試** - 成功測試了有效連線和失敗場景

整個系統展示了現代 TLS 1.3 的雙向憑證驗證機制，符合 mTLS 的安全標準。
