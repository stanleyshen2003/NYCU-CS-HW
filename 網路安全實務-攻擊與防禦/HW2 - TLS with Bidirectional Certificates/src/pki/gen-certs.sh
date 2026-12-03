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
