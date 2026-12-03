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
