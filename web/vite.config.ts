import path, { resolve } from "path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const proxyHost = process.env.PROXY_HOST || "localhost:5000";

// https://vitejs.dev/config/
export default defineConfig({
  server: {
    proxy: {
      "/api": {
        target: `http://${proxyHost}`,
        ws: true,
      },
      "/vod": {
        target: `http://${proxyHost}`,
      },
      "/clips": {
        target: `http://${proxyHost}`,
      },
      "/exports": {
        target: `http://${proxyHost}`,
      },
      "/ws": {
        target: `ws://${proxyHost}`,
        ws: true,
      },
      "/live": {
        target: `ws://${proxyHost}`,
        ws: true,
      },
    },
  },
  build: {
    rolldownOptions: {
      input: {
        main: resolve(import.meta.dirname, "index.html"),
        login: resolve(import.meta.dirname, "login.html"),
      },
      output: {
        keepNames: true,
      },
    },
  },
  plugins: [react()],
  resolve: {
    alias: [
      { find: "@", replacement: path.resolve(import.meta.dirname, "./src") },
      // monaco-worker-manager (used by monaco-yaml) imports the editor worker
      // by its old file path, which monaco-editor's exports map no longer
      // allows since 0.56
      {
        find: /^.*\/languages\/features\/(css|html|json|typescript)\/register\.js$/,
        replacement: path.resolve(
          import.meta.dirname,
          "./src/utils/stubs/emptyModule.ts",
        ),
      },
      {
        find: /^monaco-editor\/esm\/vs\/(.*)$/,
        replacement: path.resolve(
          import.meta.dirname,
          "node_modules/monaco-editor/esm/vs/$1",
        ),
      },
    ],
  },
});
