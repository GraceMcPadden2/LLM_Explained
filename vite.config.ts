/// <reference types="vitest/config" />
import { defineConfig } from 'vite';

export default defineConfig({
  base: '/LLM_Explained/',
  test: {
    environment: 'jsdom',
  },
});
