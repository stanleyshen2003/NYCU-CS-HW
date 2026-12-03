FROM ubuntu:24.04

# 安裝需要的工具
RUN apt-get update && apt-get install -y \
    curl \
    tcpdump \
    net-tools \
    ca-certificates \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# 複製憑證和測試腳本
COPY pki/certs /certs
COPY client/test-all.sh /scripts/test-all.sh
COPY capture/capture.sh /scripts/capture.sh

RUN chmod +x /scripts/*.sh

WORKDIR /app
ENTRYPOINT ["/bin/bash"]
