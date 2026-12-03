import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Next.js doesn't accept a bare `*` (single-segment wildcards are blocked).
  // `*.*.*.*` matches any IPv4 host; localhost is always allowed.
  allowedDevOrigins: ["*.*.*.*"],
};

export default nextConfig;
