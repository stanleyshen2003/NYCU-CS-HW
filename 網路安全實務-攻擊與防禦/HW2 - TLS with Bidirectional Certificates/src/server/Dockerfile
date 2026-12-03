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
