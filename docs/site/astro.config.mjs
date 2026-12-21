import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import sidebar from './sidebar.mjs';

// This project renders local static docs. No deployment target is configured.
export default defineConfig({
  output: 'static',
  trailingSlash: 'always',
  build: { format: 'directory' },
  server: { host: '127.0.0.1', port: 4321 },
  integrations: [
    starlight({
      title: 'VIr Handbook',
      description: 'Player guides, engine internals, and verified benchmark evidence.',
      sidebar,
      customCss: ['./src/styles/vir.css'],
    }),
  ],
});
