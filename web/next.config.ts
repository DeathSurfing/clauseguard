import type { NextConfig } from "next";

const apiOrigin = (process.env.API_ORIGIN ?? "http://127.0.0.1:8080").replace(
  /\/$/,
  "",
);

const nextConfig: NextConfig = {
  output: "standalone",
  experimental: {
    // Keep any remaining synchronous call alive; long analysis uses the job
    // API so this is only a backstop.
    proxyTimeout: 10 * 60 * 1000,
  },
  allowedDevOrigins: [
    "vikkonwindows.taila75710.ts.net",
    "100.66.172.11",
    "localhost",
    "127.0.0.1",
  ],
  async rewrites() {
    return [
      {
        source: "/backend/:path*",
        destination: `${apiOrigin}/:path*`,
      },
    ];
  },
  async headers() {
    return [
      {
        source: "/local-inference-worker.js",
        headers: [{ key: "Cache-Control", value: "no-store, max-age=0" }],
      },
    ];
  },
};

export default nextConfig;
